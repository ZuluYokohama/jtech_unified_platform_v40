---
name: jtech-arm64-silicon
description: >-
  Route, compile, and benchmark JTechAI workloads across Snapdragon X Plus X1P-42-100
  8-core Oryon ARM64 CPU, Qualcomm Adreno X1-45 OpenCL 3.0 GPU, and Hexagon V73 NPU
  on unified LPDDR5x memory. Use when optimizing Track A/B/C kernels or debugging
  Windows ARM64 DLL/OpenCL/QNN issues.
---

# Zenbook A14 ARM64 Heterogeneous Silicon Guide

## Workload Routing Matrix
| Silicon | Capabilities | Best Fit | Avoid |
|---|---|---|---|
| **Oryon CPU (8 cores)** | `NEON`, `SHA2`, `SHA3` (`EOR3`), `SDOT`, `I8MM`, `FP16` | Track A `sha2` midstate, Track B `simd16_hal.h`, Track C `v42` hybrid CSR/active-cluster | Scalar fallback or Prism-emulated x64 Python |
| **Adreno X1-45 GPU** | OpenCL 3.0 Platform 0 (`QUALCOMM`, 3 CUs, 7991 MB, `unified=1`) | Large batched Track A nonce scans (`>= 1M`), batched ARX rebound search | `OpenCLOn12` Platform 1 (1 CU), >8M nonces per dispatch (TDR risk) |
| **Hexagon V73 NPU** | `onnxruntime_qnn` `QNNExecutionProvider` (`INT8`/`FP16` HTP) | Dense batched `INT8`/`FP16` GEMM (`>= 256` dims) | Bitwise 32-bit modular-add SHA-256 or sequential sparse GF(2) OSD-0 |

## Critical Runtime Rules
1. Always load native ARM64 DLLs from `jtech_unified_v40\.venv\Scripts\python.exe` and call `os.add_dll_directory()` on `build/` + `C:\Program Files\LLVM\bin` for `libomp.dll`.
2. Use `CL_MEM_ALLOC_HOST_PTR` + `clEnqueueMapBuffer` for zero-copy GPU<->CPU buffers (SVM is `0x0`).
3. Keep free unified LPDDR5x > 2 GB; run `wsl --shutdown` after Linux parity checks before GPU/NPU runs.
