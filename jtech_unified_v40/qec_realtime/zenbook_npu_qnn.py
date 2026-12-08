#!/usr/bin/env python3
"""
Isolated, non-blocking Hexagon V73 NPU probe (`zenbook_npu_qnn.py`) via onnxruntime-qnn.
Benchmarks dense quantized INT8 / FP16 matrix ops (HAL qgemm / batched W=6 soft-prior
projection) on Hexagon V73 NPU vs CPUExecutionProvider & Oryon SDOT/I8MM HAL.
"""
from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

import numpy as np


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
    # TypeProto.tensor_type (1) -> Tensor(elem_type=1, shape=2)
    dims = b""
    for d in shape:
        dims += _tag_bytes(1, _tag_varint(1, d))  # Dimension.dim_value = 1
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


def build_matmul_onnx(m: int, k: int, n: int, w_f32: np.ndarray, fp16: bool = False) -> bytes:
    """Build minimal ONNX MatMul model (opset 17) in pure Python without needing `onnx` package."""
    # elem_type: FLOAT=1, FLOAT16=10
    et = 10 if fp16 else 1
    w_arr = np.ascontiguousarray(w_f32.astype(np.float16 if fp16 else np.float32))
    node = (
        _tag_bytes(1, b"X")
        + _tag_bytes(1, b"W")
        + _tag_bytes(2, b"Y")
        + _tag_bytes(4, b"MatMul")
    )
    graph = (
        _tag_bytes(1, node)
        + _tag_bytes(2, b"zenbook_gemm")
        + _tag_bytes(5, _tensor_proto("W", et, [k, n], w_arr.tobytes()))
        + _tag_bytes(11, _value_info("X", et, [m, k]))
        + _tag_bytes(12, _value_info("Y", et, [m, n]))
    )
    opset = _tag_bytes(1, b"") + _tag_varint(2, 17)
    return _tag_varint(1, 8) + _tag_bytes(8, opset) + _tag_bytes(7, graph)


def run_probe() -> None:
    try:
        import onnxruntime as ort
    except ImportError as exc:
        print(f"ZENBOOK_NPU_QNN: UNAVAILABLE (onnxruntime not installed: {exc})")
        return

    sp = Path(ort.__file__).resolve().parent.parent
    qnn_dll = sp / "onnxruntime_qnn" / "onnxruntime_providers_qnn.dll"
    qnn_ready = False
    if qnn_dll.exists() and hasattr(ort, "register_execution_provider_library"):
        try:
            ort.register_execution_provider_library("QNNExecutionProvider", str(qnn_dll))
            qnn_ready = True
        except Exception as exc:
            print(f"ZENBOOK_NPU_QNN: register EP warning: {exc}")

    print(f"=== ZENBOOK HEXAGON V73 NPU PROBE (ORT {ort.__version__}, QNN_EP={qnn_ready}) ===")
    if hasattr(ort, "get_ep_devices"):
        print("  EP Devices:", [(d.ep_name, str(d.device.type)) for d in ort.get_ep_devices()])

    rng = np.random.default_rng(42)
    with tempfile.TemporaryDirectory() as td:
        for label, m, k, n, fp16 in [
            ("GEMM_256x256_FP16", 256, 256, 256, True),
            ("GEMM_512x512_FP16", 512, 512, 512, True),
            ("GEMM_1024x1024_FP16", 1024, 1024, 1024, True),
            ("QEC_W6_SOFT_PRIOR_B64", 64, 432, 4176, True),
            ("QEC_W6_SOFT_PRIOR_B256", 256, 432, 4176, True),
        ]:
            w = rng.normal(0.0, 0.05, size=(k, n)).astype(np.float32)
            x = rng.normal(0.0, 1.0, size=(m, k)).astype(np.float16 if fp16 else np.float32)
            model_path = os.path.join(td, f"{label}.onnx")
            with open(model_path, "wb") as f:
                f.write(build_matmul_onnx(m, k, n, w, fp16=fp16))

            cpu_sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
            for _ in range(3):
                cpu_sess.run(None, {"X": x})
            t0 = time.perf_counter()
            iters = 20
            for _ in range(iters):
                y_cpu = cpu_sess.run(None, {"X": x})[0]
            cpu_ms = (time.perf_counter() - t0) * 1e3 / iters

            qnn_ms = None
            max_err = None
            if qnn_ready:
                try:
                    htp_opts = {"backend_path": str(sp / "onnxruntime_qnn" / "QnnHtp.dll")}
                    qnn_sess = ort.InferenceSession(
                        model_path,
                        providers=[("QNNExecutionProvider", htp_opts), "CPUExecutionProvider"],
                    )
                    for _ in range(3):
                        qnn_sess.run(None, {"X": x})
                    t1 = time.perf_counter()
                    for _ in range(iters):
                        y_qnn = qnn_sess.run(None, {"X": x})[0]
                    qnn_ms = (time.perf_counter() - t1) * 1e3 / iters
                    max_err = float(np.max(np.abs(y_cpu.astype(np.float32) - y_qnn.astype(np.float32))))
                except Exception as exc:
                    print(f"  {label:24s} | CPU={cpu_ms:7.3f}ms | QNN_HTP=ERR ({exc})")
                    continue

            if qnn_ms is not None:
                speedup = cpu_ms / qnn_ms if qnn_ms > 0 else 0.0
                print(
                    f"  {label:24s} | CPU={cpu_ms:7.3f}ms | QNN_HTP={qnn_ms:7.3f}ms "
                    f"| speedup={speedup:5.2f}x | max_err={max_err:.4e}"
                )
            else:
                print(f"  {label:24s} | CPU={cpu_ms:7.3f}ms | QNN_HTP=N/A")


if __name__ == "__main__":
    run_probe()
