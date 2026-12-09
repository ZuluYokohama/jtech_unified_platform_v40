#!/usr/bin/env python3
"""
Closed-Loop Hexagon V73 NPU -> Gross [[144, 12, 12]] QEC Decoder Bridge (v58)
------------------------------------------------------------------------------
Executes live closed-loop Syndrome -> Hexagon V73 INT8 QLinearMatMul -> Float32 Soft-Prior
injection into `gross_w6_tri_v46_bin`:
  1. `gross_w6_tri_v46_bin --dump-syn-bin` generates live R=12 rolling-window syndromes [N, 432].
  2. Strict QNNExecutionProvider (Hexagon V73 HTP, `session.disable_cpu_ep_fallback=1`)
     evaluates lossless INT8 QLinearMatMul `syn @ H_T -> [N, 4176]` and writes float32 priors.
  3. `gross_w6_tri_v46_bin --load-prior-bin --prior-beta B` consumes the live NPU priors
     and compares T1/T2/T3 OSD rates, syn_viol, log_err, and latency vs `beta=0` baseline.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import numpy as np

QEC_DIR = Path(__file__).resolve().parent
ROOT = QEC_DIR.parent
if str(QEC_DIR) not in sys.path:
    sys.path.insert(0, str(QEC_DIR))

from zenbook_npu_qnn import load_gross_w6_dem, build_qlinearmatmul_onnx

LINE_RE = re.compile(
    r"V46_TRI_(?P<prec>FP32|FP16)_R(?P<r>\d+).*?:\s+"
    r"p=(?P<p>[0-9.]+)\s+streams=(?P<streams>\d+)\s+rounds=(?P<rounds>\d+)\s+"
    r"syn_viol=(?P<syn_viol>\d+)\s+t1_16way=(?P<t1>\d+)\s+t2_relay=(?P<t2>\d+)\s+"
    r"t3_osd=(?P<t3>\d+)\s+log_err=(?P<log_err>\d+)\s+\(pL_cyc=(?P<pl>[0-9eE.+-]+)\)\s+"
    r"latency=(?P<lat>[0-9.]+)us/round"
)


def parse_v46_line(out: str) -> dict:
    for line in reversed(out.splitlines()):
        m = LINE_RE.search(line)
        if m:
            return {
                "precision": m.group("prec"),
                "r_stream": int(m.group("r")),
                "p": float(m.group("p")),
                "streams": int(m.group("streams")),
                "rounds": int(m.group("rounds")),
                "syn_viol": int(m.group("syn_viol")),
                "t1_16way": int(m.group("t1")),
                "t2_relay": int(m.group("t2")),
                "t3_osd": int(m.group("t3")),
                "log_err": int(m.group("log_err")),
                "pL_cyc": float(m.group("pl")),
                "latency_us_per_round": float(m.group("lat")),
            }
    raise RuntimeError(f"Could not parse gross_w6_tri_v46 output:\n{out}")


def resolve_qec_bin(fp16: bool = False) -> Path:
    stem = "gross_w6_tri_v46_fp16_bin" if fp16 else "gross_w6_tri_v46_bin"
    for name in (f"{stem}.exe", stem):
        p = ROOT / "build" / name
        if p.exists():
            return p
    raise FileNotFoundError(f"Missing QEC binary {stem} in build/")


def run_bridge(stream_batches: int = 16, prior_beta: float = 0.25, json_out: Path | None = None) -> int:
    import onnxruntime as ort

    h_t, _ = load_gross_w6_dem()
    sp = Path(ort.__file__).resolve().parent.parent
    qnn_dll = sp / "onnxruntime_qnn" / "onnxruntime_providers_qnn.dll"
    assert qnn_dll.exists() and hasattr(ort, "register_execution_provider_library"), "QNN EP DLL missing"
    try:
        ort.register_execution_provider_library("QNNExecutionProvider", str(qnn_dll))
    except Exception:
        pass
    npu_devs = [d for d in ort.get_ep_devices() if d.ep_name == "QNNExecutionProvider" and "NPU" in str(d.device.type)]
    assert len(npu_devs) >= 1, f"Strict Hexagon V73 NPU binding failed: {ort.get_ep_devices()}"

    r_stream = 12
    n_win_per_stream = r_stream - 6 + 1  # 7
    n_slots = stream_batches * 16 * n_win_per_stream

    htp_opts_int8 = {
        "backend_path": str(sp / "onnxruntime_qnn" / "QnnHtp.dll"),
        "enable_htp_fp16_precision": "0",
        "htp_performance_mode": "burst",
    }

    qec_fp32 = resolve_qec_bin(fp16=False)
    qec_fp16 = resolve_qec_bin(fp16=True)

    runs = []
    with tempfile.TemporaryDirectory() as td:
        onnx_path = Path(td) / "gross_w6_qlinearmatmul.onnx"
        onnx_path.write_bytes(build_qlinearmatmul_onnx(n_slots, 432, 4176, h_t))
        so = ort.SessionOptions()
        so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        so.add_provider_for_devices(npu_devs, htp_opts_int8)
        t_comp = time.perf_counter()
        qnn_sess = ort.InferenceSession(str(onnx_path), sess_options=so)
        npu_compile_ms = (time.perf_counter() - t_comp) * 1e3

        # Warmup
        _ = qnn_sess.run(None, {"X_u8": np.zeros((n_slots, 432), dtype=np.uint8)})[0]

        for p_phys in (0.001, 0.002, 0.003):
            syn_path = Path(td) / f"syn_{p_phys:.3f}.bin"
            prior_path = Path(td) / f"prior_{p_phys:.3f}.bin"
            extra = ["--allow-log-err"] if p_phys > 0.002 else []

            # 1. Baseline decode (beta=0) + dump live R=12 rolling-window syndromes
            cmd_base = [
                str(qec_fp32), f"{p_phys:.4f}", str(stream_batches), "8", str(r_stream),
                "--osd-cs", "4", "--seed", "584600", "--dump-syn-bin", str(syn_path), *extra,
            ]
            p_base = subprocess.run(cmd_base, capture_output=True, text=True, check=True)
            m_base = parse_v46_line(p_base.stdout)
            assert m_base["syn_viol"] == 0

            # 2. Strict Hexagon V73 HTP INT8 inference -> float32 prior binary
            syn_u8 = np.fromfile(syn_path, dtype=np.uint8).reshape(n_slots, 432)
            t0 = time.perf_counter()
            y_u8 = qnn_sess.run(None, {"X_u8": syn_u8})[0]
            npu_ms = (time.perf_counter() - t0) * 1e3
            ref_u8 = (syn_u8.astype(np.int32) @ h_t.astype(np.int32)).astype(np.uint8)
            npu_exact_err = int(np.max(np.abs(y_u8.astype(np.int32) - ref_u8.astype(np.int32))))
            assert npu_exact_err == 0, f"NPU QLinearMatMul mismatch: {npu_exact_err}"

            np.ascontiguousarray(y_u8.astype(np.float32)).tofile(prior_path)

            # 3. Closed-loop FP32 decode consuming live NPU float32 priors
            cmd_npu = [
                str(qec_fp32), f"{p_phys:.4f}", str(stream_batches), "8", str(r_stream),
                "--osd-cs", "4", "--seed", "584600",
                "--prior-beta", f"{prior_beta:.2f}", "--load-prior-bin", str(prior_path), *extra,
            ]
            p_npu = subprocess.run(cmd_npu, capture_output=True, text=True, check=True)
            m_npu = parse_v46_line(p_npu.stdout)
            assert m_npu["syn_viol"] == 0
            if p_phys <= 0.002:
                assert m_base["log_err"] == 0 and m_npu["log_err"] == 0

            rec = {
                "p": p_phys,
                "n_slots": n_slots,
                "active_windows": int((syn_u8.sum(axis=1) > 0).sum()),
                "npu_strict_htp_ms": round(npu_ms, 3),
                "npu_us_per_slot": round(npu_ms * 1e3 / n_slots, 3),
                "npu_exact_err": npu_exact_err,
                "fp32_baseline": m_base,
                "fp32_npu_prior": m_npu,
            }

            if abs(p_phys - 0.002) < 1e-6:
                p_fp16_base = subprocess.run(
                    [str(qec_fp16), f"{p_phys:.4f}", str(stream_batches), "8", str(r_stream), "--osd-cs", "4", "--seed", "584600"],
                    capture_output=True, text=True, check=True,
                )
                p_fp16_npu = subprocess.run(
                    [str(qec_fp16), f"{p_phys:.4f}", str(stream_batches), "8", str(r_stream), "--osd-cs", "4", "--seed", "584600",
                     "--prior-beta", f"{prior_beta:.2f}", "--load-prior-bin", str(prior_path)],
                    capture_output=True, text=True, check=True,
                )
                rec["fp16_baseline"] = parse_v46_line(p_fp16_base.stdout)
                rec["fp16_npu_prior"] = parse_v46_line(p_fp16_npu.stdout)
                assert rec["fp16_baseline"]["syn_viol"] == 0 and rec["fp16_baseline"]["log_err"] == 0
                assert rec["fp16_npu_prior"]["syn_viol"] == 0 and rec["fp16_npu_prior"]["log_err"] == 0

            runs.append(rec)
            print(
                f"  [p={p_phys:.3f}] NPU={npu_ms:.2f}ms ({rec['npu_us_per_slot']:.2f}us/slot, err={npu_exact_err}) | "
                f"base: syn_v={m_base['syn_viol']} log_e={m_base['log_err']} t1={m_base['t1_16way']} t2={m_base['t2_relay']} t3={m_base['t3_osd']} lat={m_base['latency_us_per_round']:.3f}us | "
                f"NPU(beta={prior_beta}): syn_v={m_npu['syn_viol']} log_e={m_npu['log_err']} t1={m_npu['t1_16way']} t2={m_npu['t2_relay']} t3={m_npu['t3_osd']} lat={m_npu['latency_us_per_round']:.3f}us"
            )

    summary = {
        "version": "v58_npu_qec_bridge",
        "ort_version": ort.__version__,
        "strict_htp_ep_verified": True,
        "npu_device": str(npu_devs[0].device.type),
        "npu_compile_ms": round(npu_compile_ms, 2),
        "prior_beta": prior_beta,
        "recommended_default_beta": 0.0,
        "runs": runs,
    }
    out_p = json_out or (ROOT / "iterations" / "v58_npu_qec_bridge.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_p}")
    return 0


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", type=int, default=16)
    ap.add_argument("--beta", type=float, default=0.25)
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()
    return run_bridge(stream_batches=args.batches, prior_beta=args.beta, json_out=args.json)


if __name__ == "__main__":
    raise SystemExit(main())
