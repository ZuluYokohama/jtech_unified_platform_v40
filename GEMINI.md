# JTechAI Unified Platform (`jtech_unified_v40 -> v44`) — Zenbook ARM64 Rules

## 1. Non-Negotiable Engineering Rules
1. **Zero Unverified Claims:** Never report a speedup, accuracy gain, or resource cut unless a compiled binary or Python V&V script just executed in this session and printed it.
2. **Strict Regression Rejection:** Every iteration runs `run_iteration_loop.py --iter <tag>` and compares against `jtech_unified_v40/iterations/history.jsonl`. Preserve seeded lines (`v35..v40`) strictly append-only. Never promote a regression as the default path.
3. **Bit-Exact Invariants:** Every SHA-256 preimage, share, or round inversion must verify bit-exact against FIPS 180-4 (`hashlib.sha256` / Genesis Block #0 `000000000019d6689c085ae165831e934ff763ae46a2a6c172b3f1b60a8ce26f`). Every Gross Code `[[144, 12, 12]]` decode must verify `syn_viol == 0` bitwise across all 432 spacetime detectors.
4. **Preserve `Mode / Source / Method` Boundary:** Protocol/V&V layers (`btc_stratum/`, `run_iteration_loop.py`) never hardcode a silicon backend; all Track A workers export `btc_scan_midstate_range` and `btc_sha256d_header`.

## 2. Zenbook A14 (`UX3407QA`) Silicon & Runtime Invariants
- **Native ARM64 Python ONLY:** Always use `jtech_unified_v40\.venv\Scripts\python.exe` (CPython 3.12 ARM64) or `py -3.13-arm64`. **NEVER** run `C:\Python314\python.exe` (emulated AMD64; fails with `WinError 193` on ARM64 DLLs).
- **No Silent `#if HAS_AVX512` No-Ops:** Every SIMD kernel in `methods_arx/` and `qec_realtime/` must route through `qec_realtime/simd16_hal.h` and `qec_realtime/platform_compat.h` so ARM64 NEON executes identically to AVX-512.
- **Heterogeneous Silicon Routing:**
  - **Oryon 8-Core CPU:** `NEON` + `SHA2` (`vsha256hq_u32`) + `SHA3` (`veor3q_u32`) + `SDOT` + `I8MM` + `FP16`.
  - **Adreno X1-45 GPU:** Native `QUALCOMM Snapdragon(TM)` OpenCL 3.0 (Platform 0, 3 CUs, `unified=1` -> `CL_MEM_ALLOC_HOST_PTR` zero-copy). Avoid `OpenCLOn12` (Platform 1).
  - **Hexagon V73 NPU:** `onnxruntime_qnn` (`QNNExecutionProvider` via `register_execution_provider_library`). Dense `INT8`/`FP16` tensor ops only; never bitwise SHA-256.
- **Unified Memory Headroom:** 15.61 GB LPDDR5x total; run `wsl --shutdown` after WSL2 checks before heavy Windows GPU/NPU benchmarks.

## 3. On-Demand Workspace Skills
- `.agents/skills/jtech-vv-iteration/SKILL.md` — build, Gate 0–4 V&V, and regression rollback.
- `.agents/skills/jtech-arm64-silicon/SKILL.md` — ARM64 CPU/OpenCL/QNN routing & compilation.
- `.agents/skills/jtech-fleet-dispatch/SKILL.md` — C ABI contract, `DISTRIBUTED_WORKER_MODE`, and HMAC `sheaf_verify.Ledger`.
