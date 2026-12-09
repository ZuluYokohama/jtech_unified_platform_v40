#!/usr/bin/env python3
"""
Zero-Copy In-Process uint8 Hexagon V73 NPU -> Gross [[144, 12, 12]] QEC Bridge (v59)
-------------------------------------------------------------------------------------
Eliminates v58's ~30 MB float32 disk I/O + subprocess spawn overhead:
  1. Calls build/gross_w6_tri_v46.dll (`gross_w6_tri_v46_run_mem`) in-process via ctypes
     to populate live R=12 rolling-window syndromes directly in caller-owned unified RAM.
  2. Executes strict Hexagon V73 HTP (`QNNExecutionProvider`, `disable_cpu_ep_fallback=1`)
     INT8 QLinearMatMul (`syn @ H_T -> y_u8`), asserting `npu_exact_err == 0`.
  3. Passes `y_u8` directly as `uint8_t*` into both FP32 & FP16 QEC DLLs (`4x` less RAM
     traffic than float32), sweeping `prior_beta in {0.0, 0.25, 0.50, 0.75, 1.00, 1.25}`
     and validating any winner across all 24,576 R=12 rounds (128 batches) at p <= 0.002!
"""
from __future__ import annotations

import ctypes
import json
import os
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


class GrossV46Metrics(ctypes.Structure):
    _fields_ = [
        ("precision_fp16", ctypes.c_int32),
        ("r_stream", ctypes.c_int32),
        ("streams", ctypes.c_int32),
        ("rounds", ctypes.c_int32),
        ("syn_viol", ctypes.c_int32),
        ("t1_16way", ctypes.c_int32),
        ("t2_relay", ctypes.c_int32),
        ("t3_osd", ctypes.c_int32),
        ("log_err", ctypes.c_int32),
        ("p_phys", ctypes.c_double),
        ("pL_cyc", ctypes.c_double),
        ("latency_us_per_round", ctypes.c_double),
    ]

    def to_dict(self) -> dict:
        return {
            "precision": "FP16" if self.precision_fp16 else "FP32",
            "r_stream": int(self.r_stream),
            "p": round(float(self.p_phys), 6),
            "streams": int(self.streams),
            "rounds": int(self.rounds),
            "syn_viol": int(self.syn_viol),
            "t1_16way": int(self.t1_16way),
            "t2_relay": int(self.t2_relay),
            "t3_osd": int(self.t3_osd),
            "log_err": int(self.log_err),
            "pL_cyc": float(self.pL_cyc),
            "latency_us_per_round": round(float(self.latency_us_per_round), 3),
        }


def _load_qec_dll(fp16: bool = False) -> ctypes.CDLL:
    build_dir = ROOT / "build"
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(build_dir))
        llvm_bin = Path(r"C:\Program Files\LLVM\bin")
        if llvm_bin.exists():
            os.add_dll_directory(str(llvm_bin))
    name = "gross_w6_tri_v46_fp16.dll" if fp16 else "gross_w6_tri_v46.dll"
    lib_path = build_dir / name
    assert lib_path.exists(), f"Missing {lib_path}"
    lib = ctypes.CDLL(str(lib_path))
    lib.gross_w6_tri_v46_run_mem.argtypes = [
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(GrossV46Metrics),
    ]
    lib.gross_w6_tri_v46_run_mem.restype = ctypes.c_int
    return lib


def _init_strict_npu_session(n_slots: int, h_t: np.ndarray, onnx_dir: Path):
    import onnxruntime as ort

    sp = Path(ort.__file__).resolve().parent.parent
    qnn_dll = sp / "onnxruntime_qnn" / "onnxruntime_providers_qnn.dll"
    assert qnn_dll.exists() and hasattr(ort, "register_execution_provider_library"), "QNN EP DLL missing"
    try:
        ort.register_execution_provider_library("QNNExecutionProvider", str(qnn_dll))
    except Exception:
        pass
    npu_devs = [d for d in ort.get_ep_devices() if d.ep_name == "QNNExecutionProvider" and "NPU" in str(d.device.type)]
    assert len(npu_devs) >= 1, f"Strict Hexagon V73 NPU binding failed: {ort.get_ep_devices()}"

    onnx_path = onnx_dir / f"gross_w6_qlinearmatmul_{n_slots}.onnx"
    onnx_path.write_bytes(build_qlinearmatmul_onnx(n_slots, 432, 4176, h_t))
    so = ort.SessionOptions()
    so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    so.add_provider_for_devices(
        npu_devs,
        {
            "backend_path": str(sp / "onnxruntime_qnn" / "QnnHtp.dll"),
            "enable_htp_fp16_precision": "0",
            "htp_performance_mode": "burst",
        },
    )
    t0 = time.perf_counter()
    sess = ort.InferenceSession(str(onnx_path), sess_options=so)
    compile_ms = (time.perf_counter() - t0) * 1e3
    _ = sess.run(None, {"X_u8": np.zeros((n_slots, 432), dtype=np.uint8)})[0]
    return ort.__version__, str(npu_devs[0].device.type), compile_ms, sess


def main() -> int:
    lib_fp32 = _load_qec_dll(fp16=False)
    lib_fp16 = _load_qec_dll(fp16=True)
    h_t, _ = load_gross_w6_dem()

    r_stream = 12
    n_win = r_stream - 6 + 1  # 7
    sweep_batches = 16
    n_slots_sweep = sweep_batches * 16 * n_win  # 1,792
    betas = [0.0, 0.25, 0.50, 0.75, 1.00, 1.25]
    seed = 594600

    with tempfile.TemporaryDirectory() as td:
        ort_ver, npu_dev, npu_compile_ms, sess_sweep = _init_strict_npu_session(n_slots_sweep, h_t, Path(td))

        print(f"=== GROSS W6 v59 ZERO-COPY uint8 NPU BRIDGE (strict HTP err==0) | compile={npu_compile_ms:.1f}ms ===")
        sweep_runs = []
        syn_u8 = np.zeros((n_slots_sweep, 432), dtype=np.uint8)

        for p_phys in (0.001, 0.002, 0.003):
            allow_err = 1 if p_phys > 0.002 else 0
            # Baseline beta=0 (and dump syndromes in RAM)
            m0 = GrossV46Metrics()
            rc = lib_fp32.gross_w6_tri_v46_run_mem(
                p_phys, sweep_batches, 8, r_stream, 4, seed, allow_err, 0.0,
                None, syn_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), ctypes.byref(m0),
            )
            assert rc == 0 and m0.syn_viol == 0

            # Strict Hexagon V73 NPU inference -> uint8 prior directly in unified RAM
            t0 = time.perf_counter()
            y_u8 = np.ascontiguousarray(sess_sweep.run(None, {"X_u8": syn_u8})[0], dtype=np.uint8)
            npu_ms = (time.perf_counter() - t0) * 1e3
            ref_u8 = (syn_u8.astype(np.int32) @ h_t.astype(np.int32)).astype(np.uint8)
            npu_err = int(np.max(np.abs(y_u8.astype(np.int32) - ref_u8.astype(np.int32))))
            assert npu_err == 0, f"NPU exact err != 0: {npu_err}"

            beta_rows = []
            for b in betas:
                mf32 = GrossV46Metrics()
                mf16 = GrossV46Metrics()
                p_ptr = y_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if b > 0.0 else None
                rc32 = lib_fp32.gross_w6_tri_v46_run_mem(
                    p_phys, sweep_batches, 8, r_stream, 4, seed, allow_err, b,
                    p_ptr, None, ctypes.byref(mf32),
                )
                rc16 = lib_fp16.gross_w6_tri_v46_run_mem(
                    p_phys, sweep_batches, 8, r_stream, 4, seed, allow_err, b,
                    p_ptr, None, ctypes.byref(mf16),
                )
                assert rc32 == 0 and rc16 == 0
                assert mf32.syn_viol == 0 and mf16.syn_viol == 0
                if p_phys <= 0.002:
                    assert mf32.log_err == 0 and mf16.log_err == 0
                beta_rows.append({"beta": b, "fp32": mf32.to_dict(), "fp16": mf16.to_dict()})

            print(
                f"  [p={p_phys:.3f}] NPU={npu_ms:.2f}ms ({npu_ms*1e3/n_slots_sweep:.2f}us/slot, err={npu_err}) | "
                + " | ".join(
                    f"b={r['beta']:.2f}: fp32={r['fp32']['latency_us_per_round']:.2f}us(t2={r['fp32']['t2_relay']},le={r['fp32']['log_err']}) "
                    f"fp16={r['fp16']['latency_us_per_round']:.2f}us"
                    for r in beta_rows
                )
            )
            sweep_runs.append(
                {
                    "p": p_phys,
                    "n_slots": n_slots_sweep,
                    "active_windows": int((syn_u8.sum(axis=1) > 0).sum()),
                    "npu_strict_htp_ms": round(npu_ms, 3),
                    "npu_us_per_slot": round(npu_ms * 1e3 / n_slots_sweep, 3),
                    "npu_exact_err": npu_err,
                    "beta_sweep": beta_rows,
                }
            )

        # Pick best non-zero beta at p=0.002 (lowest avg(fp32, fp16) latency with zero errors)
        p2_rows = next(r["beta_sweep"] for r in sweep_runs if abs(r["p"] - 0.002) < 1e-6)
        base_row = next(r for r in p2_rows if r["beta"] == 0.0)
        cand_rows = [r for r in p2_rows if r["beta"] > 0.0]
        best_cand = min(cand_rows, key=lambda r: r["fp32"]["latency_us_per_round"] + r["fp16"]["latency_us_per_round"])
        cand_beta = best_cand["beta"]

        # Full 128-batch (= 24,576 rounds) regression lock at p=0.001 & p=0.002!
        lock_batches = 128
        n_slots_lock = lock_batches * 16 * n_win  # 14,336
        _, _, lock_comp_ms, sess_lock = _init_strict_npu_session(n_slots_lock, h_t, Path(td))
        syn_lock = np.zeros((n_slots_lock, 432), dtype=np.uint8)
        lock_results = []
        all_lock_strict_beat = True

        for p_phys in (0.001, 0.002):
            m_b0_32, m_b0_16 = GrossV46Metrics(), GrossV46Metrics()
            assert lib_fp32.gross_w6_tri_v46_run_mem(
                p_phys, lock_batches, 8, r_stream, 0, seed, 0, 0.0,
                None, syn_lock.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), ctypes.byref(m_b0_32),
            ) == 0
            assert lib_fp16.gross_w6_tri_v46_run_mem(
                p_phys, lock_batches, 8, r_stream, 0, seed, 0, 0.0,
                None, None, ctypes.byref(m_b0_16),
            ) == 0

            t0 = time.perf_counter()
            y_lock_u8 = np.ascontiguousarray(sess_lock.run(None, {"X_u8": syn_lock})[0], dtype=np.uint8)
            npu_lock_ms = (time.perf_counter() - t0) * 1e3
            ref_lock_u8 = (syn_lock.astype(np.int32) @ h_t.astype(np.int32)).astype(np.uint8)
            npu_lock_err = int(np.max(np.abs(y_lock_u8.astype(np.int32) - ref_lock_u8.astype(np.int32))))
            assert npu_lock_err == 0

            m_c_32, m_c_16 = GrossV46Metrics(), GrossV46Metrics()
            p_ptr = y_lock_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
            assert lib_fp32.gross_w6_tri_v46_run_mem(
                p_phys, lock_batches, 8, r_stream, 0, seed, 0, cand_beta,
                p_ptr, None, ctypes.byref(m_c_32),
            ) == 0
            assert lib_fp16.gross_w6_tri_v46_run_mem(
                p_phys, lock_batches, 8, r_stream, 0, seed, 0, cand_beta,
                p_ptr, None, ctypes.byref(m_c_16),
            ) == 0
            assert m_b0_32.syn_viol == 0 and m_b0_32.log_err == 0
            assert m_b0_16.syn_viol == 0 and m_b0_16.log_err == 0
            assert m_c_32.syn_viol == 0 and m_c_32.log_err == 0
            assert m_c_16.syn_viol == 0 and m_c_16.log_err == 0

            if not (
                m_c_32.latency_us_per_round < m_b0_32.latency_us_per_round
                and m_c_16.latency_us_per_round < m_b0_16.latency_us_per_round
            ):
                all_lock_strict_beat = False

            print(
                f"  [LOCK 24,576 rnds p={p_phys:.3f}] NPU={npu_lock_ms:.2f}ms (err={npu_lock_err}) | "
                f"b=0.00 fp32={m_b0_32.latency_us_per_round:.3f}us fp16={m_b0_16.latency_us_per_round:.3f}us | "
                f"b={cand_beta:.2f} fp32={m_c_32.latency_us_per_round:.3f}us fp16={m_c_16.latency_us_per_round:.3f}us"
            )
            lock_results.append(
                {
                    "p": p_phys,
                    "n_slots": n_slots_lock,
                    "npu_ms": round(npu_lock_ms, 3),
                    "npu_exact_err": npu_lock_err,
                    "beta_0": {"fp32": m_b0_32.to_dict(), "fp16": m_b0_16.to_dict()},
                    f"beta_{cand_beta:.2f}": {"fp32": m_c_32.to_dict(), "fp16": m_c_16.to_dict()},
                }
            )

    rec_default = cand_beta if all_lock_strict_beat else 0.0
    out_p = ROOT / "iterations" / "v59_npu_qec_bridge.json"
    summary = {
        "version": "v59_zero_copy_uint8_npu_qec",
        "ort_version": ort_ver,
        "npu_device": npu_dev,
        "strict_htp_ep_verified": True,
        "candidate_beta": cand_beta,
        "recommended_default_beta": rec_default,
        "sweep_runs": sweep_runs,
        "lock_24576_rounds": lock_results,
    }
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_p} | recommended_default_beta={rec_default}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
