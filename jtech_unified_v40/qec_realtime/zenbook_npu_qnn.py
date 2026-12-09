#!/usr/bin/env python3
"""
Hexagon V73 NPU QEC Syndrome-Projection Probe (`zenbook_npu_qnn.py`) via onnxruntime-qnn.
Extracts the real Gross Code [[144, 12, 12]] W=6 parity-check transpose H_T (432 x 4176)
from `gross144_w6_rough_dem.h`, samples real p=0.002 & p=0.005 syndromes, and benchmarks
FP16 MatMul, UINT8 QDQ MatMul, and QLinearMatMul under strict QNNExecutionProvider
(with CPU fallback explicitly disabled so HTP execution is proven, never faked).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def _pack_varint(n: int) -> bytes:
    out = bytearray()
    while n >= 0x80:
        out.append((n & 0x7F) | 0x80)
        n >>= 7
    out.append(n)
    return bytes(out)


def _tag_bytes(field: int, data: bytes) -> bytes:
    return _pack_varint((field << 3) | 2) + _pack_varint(len(data)) + data


def _tag_varint(field: int, val: int) -> bytes:
    return _pack_varint((field << 3) | 0) + _pack_varint(val)


def _tensor_type(elem_type: int, shape: list[int]) -> bytes:
    dims = b""
    for d in shape:
        dims += _tag_bytes(1, _tag_varint(1, d))
    tt = _tag_varint(1, elem_type) + _tag_bytes(2, dims)
    return _tag_bytes(1, tt)


def _value_info(name: str, elem_type: int, shape: list[int]) -> bytes:
    return _tag_bytes(1, name.encode()) + _tag_bytes(2, _tensor_type(elem_type, shape))


def _tensor_proto(name: str, elem_type: int, dims: list[int], raw: bytes) -> bytes:
    b = b""
    for d in dims:
        b += _tag_varint(1, d)
    b += _tag_varint(2, elem_type)
    b += _tag_bytes(8, name.encode())
    b += _tag_bytes(9, raw)
    return b


def _node(op_type: str, inputs: list[str], outputs: list[str]) -> bytes:
    b = b""
    for i in inputs:
        b += _tag_bytes(1, i.encode())
    for o in outputs:
        b += _tag_bytes(2, o.encode())
    b += _tag_bytes(4, op_type.encode())
    return b


def _wrap_graph(nodes: list[bytes], inits: list[bytes], inputs: list[bytes], outputs: list[bytes], name: str) -> bytes:
    graph = b""
    for nd in nodes:
        graph += _tag_bytes(1, nd)
    graph += _tag_bytes(2, name.encode())
    for init in inits:
        graph += _tag_bytes(5, init)
    for vi in inputs:
        graph += _tag_bytes(11, vi)
    for vo in outputs:
        graph += _tag_bytes(12, vo)
    opset = _tag_bytes(1, b"") + _tag_varint(2, 17)
    return _tag_varint(1, 8) + _tag_bytes(8, opset) + _tag_bytes(7, graph)


def build_matmul_onnx(m: int, k: int, n: int, w_f32: np.ndarray, fp16: bool = True) -> bytes:
    # FLOAT=1, FLOAT16=10
    et = 10 if fp16 else 1
    w_arr = np.ascontiguousarray(w_f32.astype(np.float16 if fp16 else np.float32))
    nd = _node("MatMul", ["X", "W"], ["Y"])
    return _wrap_graph(
        [nd],
        [_tensor_proto("W", et, [k, n], w_arr.tobytes())],
        [_value_info("X", et, [m, k])],
        [_value_info("Y", et, [m, n])],
        "qec_fp16_matmul",
    )


def build_u8_qdq_matmul_onnx(m: int, k: int, n: int, w_u8: np.ndarray) -> bytes:
    # UINT8=2, FLOAT=1
    scale_one = np.array(1.0, dtype=np.float32).tobytes()
    zp_zero = np.array(0, dtype=np.uint8).tobytes()
    w_bytes = np.ascontiguousarray(w_u8.astype(np.uint8)).tobytes()
    nodes = [
        _node("QuantizeLinear", ["X", "s1", "z0"], ["X_q"]),
        _node("DequantizeLinear", ["X_q", "s1", "z0"], ["X_dq"]),
        _node("DequantizeLinear", ["W_q", "s1", "z0"], ["W_dq"]),
        _node("MatMul", ["X_dq", "W_dq"], ["Y_mm"]),
        _node("QuantizeLinear", ["Y_mm", "s1", "z0"], ["Y_q"]),
        _node("DequantizeLinear", ["Y_q", "s1", "z0"], ["Y"]),
    ]
    inits = [
        _tensor_proto("W_q", 2, [k, n], w_bytes),
        _tensor_proto("s1", 1, [], scale_one),
        _tensor_proto("z0", 2, [], zp_zero),
    ]
    return _wrap_graph(
        nodes, inits,
        [_value_info("X", 1, [m, k])],
        [_value_info("Y", 1, [m, n])],
        "qec_u8_qdq_matmul",
    )


def build_qlinearmatmul_onnx(m: int, k: int, n: int, w_u8: np.ndarray) -> bytes:
    scale_one = np.array(1.0, dtype=np.float32).tobytes()
    zp_zero = np.array(0, dtype=np.uint8).tobytes()
    w_bytes = np.ascontiguousarray(w_u8.astype(np.uint8)).tobytes()
    nd = _node("QLinearMatMul", ["X_u8", "s1", "z0", "W_u8", "s1", "z0", "s1", "z0"], ["Y_u8"])
    inits = [
        _tensor_proto("W_u8", 2, [k, n], w_bytes),
        _tensor_proto("s1", 1, [], scale_one),
        _tensor_proto("z0", 2, [], zp_zero),
    ]
    return _wrap_graph(
        [nd], inits,
        [_value_info("X_u8", 2, [m, k])],
        [_value_info("Y_u8", 2, [m, n])],
        "qec_qlinearmatmul_u8",
    )


def load_gross_w6_dem() -> tuple[np.ndarray, np.ndarray]:
    """Extract exact H_T (432, 4176) and W6_COEFF_SUM (4176,) from gross144_w6_rough_dem.h."""
    hdr = ROOT / "qec_realtime" / "gross144_w6_rough_dem.h"
    txt = hdr.read_text(encoding="utf-8")

    m_cs = re.search(r"W6_COEFF_SUM\[(?:W6_N|4176)\]\s*=\s*\{([^;]+)\};", txt, re.S)
    assert m_cs, "Could not find W6_COEFF_SUM"
    coeff_sum = np.fromstring(m_cs.group(1).replace("f", ""), sep=",", dtype=np.float32)
    assert coeff_sum.shape == (4176,), f"Unexpected coeff_sum shape {coeff_sum.shape}"

    m_hc = re.search(r"W6_H_COL\[(?:W6_N|4176)\]\[7\]\s*=\s*\{(.*?)\};", txt, re.S)
    assert m_hc, "Could not find W6_H_COL"
    words_hex = re.findall(r"0x[0-9a-fA-F]+ULL", m_hc.group(1))
    assert len(words_hex) == 4176 * 7, f"Expected 29232 words, got {len(words_hex)}"
    h_words = np.array([int(x[:-3], 16) for x in words_hex], dtype=np.uint64).reshape(4176, 7)

    # Bit-unpack H_T[c, v] = bit c of H_COL[v]
    h_t = np.zeros((432, 4176), dtype=np.uint8)
    for c in range(432):
        w = c >> 6
        b = np.uint64(c & 63)
        h_t[c, :] = ((h_words[:, w] >> b) & np.uint64(1)).astype(np.uint8)
    assert int(h_t.sum()) == 16344, f"Expected 16344 edges in W6 H_T, got {int(h_t.sum())}"
    return h_t, coeff_sum


def sample_real_syndromes(h_t: np.ndarray, coeff_sum: np.ndarray, n_shots: int, p_phys: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pv = np.clip(coeff_sum[:4104].astype(np.float64) * p_phys, 1e-12, 0.45)
    errs = (rng.random((n_shots, 4104)) < pv[None, :]).astype(np.uint8)
    syn = (errs @ h_t[:, :4104].T) & 1
    return syn.astype(np.uint8)


def _bench_pair(ort, model_path: str, inp_name: str, x_arr: np.ndarray, ref_y: np.ndarray,
                npu_devs: list, htp_opts: dict) -> dict:
    cpu_sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    for _ in range(3):
        cpu_sess.run(None, {inp_name: x_arr})
    iters = 20 if x_arr.shape[0] <= 256 else 10
    t0 = time.perf_counter()
    for _ in range(iters):
        y_cpu = cpu_sess.run(None, {inp_name: x_arr})[0]
    cpu_ms = (time.perf_counter() - t0) * 1e3 / iters
    cpu_err = float(np.max(np.abs(y_cpu.astype(np.float32) - ref_y.astype(np.float32))))

    out = {"cpu_ms": round(cpu_ms, 3), "cpu_err": cpu_err, "qnn_ms": None, "speedup": None, "qnn_err": None, "status": "N/A"}
    if not npu_devs:
        return out
    try:
        # STRICT QNNExecutionProvider via add_provider_for_devices ONLY — zero CPU EP fallback
        so = ort.SessionOptions()
        so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        so.add_provider_for_devices(npu_devs, htp_opts)
        qnn_sess = ort.InferenceSession(model_path, sess_options=so)
        for _ in range(3):
            qnn_sess.run(None, {inp_name: x_arr})
        t1 = time.perf_counter()
        for _ in range(iters):
            y_qnn = qnn_sess.run(None, {inp_name: x_arr})[0]
        qnn_ms = (time.perf_counter() - t1) * 1e3 / iters
        qnn_err = float(np.max(np.abs(y_qnn.astype(np.float32) - ref_y.astype(np.float32))))
        out["qnn_ms"] = round(qnn_ms, 3)
        out["speedup"] = round(cpu_ms / qnn_ms, 3) if qnn_ms > 0 else 0.0
        out["qnn_err"] = qnn_err
        out["us_per_window"] = round(qnn_ms * 1e3 / x_arr.shape[0], 3)
        out["status"] = "STRICT_HTP_PASS"
    except Exception as exc:
        out["status"] = f"STRICT_HTP_ERR: {str(exc).splitlines()[0][:140]}"
    return out


def run_probe(json_out: Path | None = None) -> int:
    try:
        import onnxruntime as ort
    except ImportError as exc:
        print(f"ZENBOOK_NPU_QNN: UNAVAILABLE (onnxruntime not installed: {exc})")
        return 1

    h_t, coeff_sum = load_gross_w6_dem()
    sp = Path(ort.__file__).resolve().parent.parent
    qnn_dll = sp / "onnxruntime_qnn" / "onnxruntime_providers_qnn.dll"
    qnn_ready = False
    npu_devs = []
    if qnn_dll.exists() and hasattr(ort, "register_execution_provider_library"):
        try:
            ort.register_execution_provider_library("QNNExecutionProvider", str(qnn_dll))
            qnn_ready = True
            npu_devs = [d for d in ort.get_ep_devices() if d.ep_name == "QNNExecutionProvider" and "NPU" in str(d.device.type)]
        except Exception as exc:
            print(f"ZENBOOK_NPU_QNN: register EP warning: {exc}")

    print(f"=== ZENBOOK HEXAGON V73 NPU GROSS-QEC PROBE (ORT {ort.__version__}, QNN_EP={qnn_ready}, NPU_DEVS={len(npu_devs)}, H_T={h_t.shape}, nnz={int(h_t.sum())}) ===")
    if hasattr(ort, "get_ep_devices"):
        print("  EP Devices:", [(d.ep_name, str(d.device.type)) for d in ort.get_ep_devices()])

    htp_opts_fp16 = {
        "backend_path": str(sp / "onnxruntime_qnn" / "QnnHtp.dll"),
        "enable_htp_fp16_precision": "1",
        "htp_performance_mode": "burst",
    }
    htp_opts_int8 = {
        "backend_path": str(sp / "onnxruntime_qnn" / "QnnHtp.dll"),
        "enable_htp_fp16_precision": "0",
        "htp_performance_mode": "burst",
    }

    rows = []
    with tempfile.TemporaryDirectory() as td:
        for p_phys in (0.002, 0.005):
            print(f"\n--- Real Gross W=6 Syndromes @ p={p_phys:.3f} (S @ H_T: [B, 432] x [432, 4176]) ---")
            for b in (64, 256, 1024, 2048):
                syn_u8 = sample_real_syndromes(h_t, coeff_sum, b, p_phys, seed=46000 + b + int(p_phys * 10000))
                ref_i32 = syn_u8.astype(np.int32) @ h_t.astype(np.int32)
                mean_act = float(syn_u8.sum(axis=1).mean())

                # 1) FP16 MatMul
                p_fp16 = os.path.join(td, f"fp16_{b}.onnx")
                Path(p_fp16).write_bytes(build_matmul_onnx(b, 432, 4176, h_t.astype(np.float32), fp16=True))
                r_fp16 = _bench_pair(ort, p_fp16, "X", syn_u8.astype(np.float16), ref_i32, npu_devs, htp_opts_fp16)

                # 2) UINT8 QDQ MatMul
                p_qdq = os.path.join(td, f"u8qdq_{b}.onnx")
                Path(p_qdq).write_bytes(build_u8_qdq_matmul_onnx(b, 432, 4176, h_t))
                r_qdq = _bench_pair(ort, p_qdq, "X", syn_u8.astype(np.float32), ref_i32, npu_devs, htp_opts_int8)

                # 3) Direct QLinearMatMul UINT8
                p_ql = os.path.join(td, f"qlinear_{b}.onnx")
                Path(p_ql).write_bytes(build_qlinearmatmul_onnx(b, 432, 4176, h_t))
                r_ql = _bench_pair(ort, p_ql, "X_u8", syn_u8, ref_i32, npu_devs, htp_opts_int8)

                for mode_name, r in [("FP16_MATMUL", r_fp16), ("U8_QDQ_MATMUL", r_qdq), ("QLINEAR_U8", r_ql)]:
                    qstr = f"{r['qnn_ms']:7.3f}ms ({r['speedup']:5.2f}x, {r.get('us_per_window', 0):6.2f}us/win, err={r['qnn_err']:.1e})" if r["qnn_ms"] is not None else r["status"]
                    print(f"  p={p_phys:.3f} B={b:4d} (nnz_syn={mean_act:4.1f}) {mode_name:14s} | CPU={r['cpu_ms']:7.3f}ms | NPU={qstr}")
                    rows.append({"p": p_phys, "batch": b, "mean_syn_wt": round(mean_act, 2), "mode": mode_name, **r})

    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps({"ort_version": ort.__version__, "qnn_ready": qnn_ready, "results": rows}, indent=2), encoding="utf-8")
        print(f"\n[SAVED] {json_out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()
    return run_probe(args.json)


if __name__ == "__main__":
    raise SystemExit(main())
