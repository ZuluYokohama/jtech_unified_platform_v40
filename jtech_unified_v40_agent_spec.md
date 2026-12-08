# JTechAI Unified Platform (v40 -> v44) — Agentic AI Specification & Execution Plan

**Target Archive:** `jtech_unified_platform_v40.zip` (extracts to `jtech_unified_v40/`)  
**Target Silicon Fleet:**
- **`DEVn-1`:** Multi-core x86_64 AVX-512 + NVIDIA Blackwell RTX 5070 (`sm_120`, CUDA 12.8+)
- **`LapBeast`:** x86_64 AVX-512 workstation
- **`Zenbook`:** 8-core ARM64 NEON + unified LPDDR5x memory (CPU/iGPU/NPU zero-copy)

---

## 1. Mission & Operating Principles

You are an autonomous systems & cryptanalytic engineering agent maintaining and advancing the **JTechAI Unified Platform**. Every code change MUST follow four non-negotiable rules:

1. **Zero Unverified Claims:** Never report a speedup, accuracy gain, or resource cut unless a compiled binary or Python V&V script just executed and printed it.
2. **Strict Regression Rejection:** Every iteration runs `python3 run_iteration_loop.py --iter <tag>` and compares against the last entry in `iterations/history.jsonl`. If a candidate optimization regresses throughput or accuracy (e.g., v40 Tier-1 active-cluster indirect indexing was slower than v39 contiguous CSR on 16-stream lockstep SIMD), **revert or scope it**—never ship a regression as the default path.
3. **Bit-Exact Cryptographic & QEC Invariants:** Every SHA-256 preimage, share, or round inversion must verify bit-exact against FIPS 180-4 (`hashlib.sha256` / Genesis Block #0). Every Gross Code `[[144, 12, 12]]` decode must verify `syn_viol == 0` bitwise across all spacetime detectors.
4. **Preserve the `Mode / Source / Method` Boundary:** Protocol/V&V layers (`btc_stratum/`, `run_iteration_loop.py`) never hardcode a single silicon backend; all compute backends plug in through clean C ABIs.

---

## 2. Repository Layout (`jtech_unified_v40/`)

```text
jtech_unified_v40/
├── build_all.sh                                  # Auto-detects x86_64 AVX-512 vs ARM64 NEON, compiles all C targets
├── qualify_bare_metal.sh                         # Full bare-metal qualification (CPU + CUDA sm_120 if nvcc present)
├── run_iteration_loop.py                         # Closed-loop 3-track V&V runner + delta logger
├── iterations/
│   ├── history.jsonl                             # Append-only iteration scorecard (v35..v40 seeded)
│   └── v40_complete_vv.json                      # Sealed v40 reference metrics
├── btc_stratum/                                  # TRACK A: Live Bitcoin Stratum V1 API & Workers
│   ├── stratum_v1_emulator.py                    # Local TCP/JSON-RPC Stratum V1 pool (BIP-320 mask 0x1fffe000)
│   ├── framework.py                              # Mode / Source / Method orchestrator
│   ├── btc_sha256d_avx512_worker_v36.c           # C11 16-way AVX-512 + OpenMP Midstate + Block-2 R61 early-exit
│   ├── btc_cuda_sm120.cu                         # Blackwell RTX 5070 sm_120 CUDA drop-in (same C ABI)
│   └── README_EXTERNAL_FLEET.md                  # Fleet build & swap instructions
├── methods_arx/                                  # TRACK B: SHA-256 Inward-Projection & Dual-Clock ARX Engines
│   ├── sha256_inward_projection_v30.c            # Closed-form R=8..16 256/256-bit preimages (0.093 us)
│   ├── sha256_r20_24_biclique_relay_v31.c        # S_16-pinned AVX-512 R=20..24 + coupled 2-stage ARX Relay-BP
│   ├── sha256_nonlinear_arx_seam_v32.c           # 96-bit W[16..18] neutral seam + dual-clock nonlinear Relay-BP
│   ├── sha256_phase_decimation_v33.c             # Phase-buffered iterative belief decimation
│   ├── sha256_telemetry_beam_v34.c               # 100% blind 32/32 T1 (96.2%) & T2 (97.6%) + 32x32 GF(2) snap
│   ├── arx_abstraction_pipeline_v37.c            # Composable 64-bit blind full-round inverter (90.4%, 0.404 ms)
│   ├── sha256_middle_out_rebound_v38.c           # 2R 128-bit (85.3%) & 3R 192-bit (81.7%) blind chains + S_16 probe
│   ├── sha256_local_collision_v39.c              # 1-sided active e-cancellation pushing signal to R=23
│   └── sha256_2sided_bubble_v40.c                # 2-sided closed 256-bit state-collision bubble (R=16->R=25, 100%)
├── qec_realtime/                                 # TRACK C: Gross Code [[144, 12, 12]] 3D Circuit-Level QEC
│   ├── tri_machine_hal.c / .h                    # 64-byte ZMM-aligned arena & ISA detection
│   ├── gross144_3d_circuit_dem.h                 # W=4 (288 dets, 2,520 mechs) CNOT-hook DEM
│   ├── gross144_w6_rough_dem.h                   # W=6 (432 dets, 4,104 phys + 72 rough vars, 16,344 edges)
│   ├── gross_144_12_12_r4_circuit.stim / .dem    # Runnable Stim circuit & DEM for PyMatching/BPosd cross-check
│   ├── gross_w6_infinite_stream_v29.c            # R=100 continuous stream (0/204,800 errs at p<=0.002)
│   ├── gross_w6_r12_memory_v39.c                 # Bravyi et al. R=12 memory curve (0/73,728 errs, 38.4 us/rnd 2T)
│   └── gross_w6_active_cluster_v40.c             # Active-cluster subgraph Tier-1 study (profiled vs v39 CSR)
└── ftqc_stack/kernels/                           # 33 `.kmx` logical kernels (30/30 Tri-HAL certified)
```

---

## 3. Stable C ABI Contract (`btc_stratum/`)

All Track A compute backends (CPU AVX-512, ARM64 NEON, CUDA `sm_120`, or remote RPC shims) MUST export this exact symbol:

```c
int btc_scan_midstate_range(
    const uint8_t header80[80],
    uint32_t nonce_start,
    uint32_t count,
    int min_leading_zero_bits,
    int n_threads,
    uint32_t *out_nonces,
    int max_out,
    double *elapsed_ms_out
);
```

---

## 4. Mandatory V&V Acceptance Gates (Must All PASS Every Iteration)

| Gate | Track | Verification Requirement | Failure Action |
|---|---|---|---|
| **Gate 0** | A (BTC) | Bitcoin Genesis Block #0 (`nonce=2083236893`) hashes to exact `000000000019d6689c085ae165831e934ff763ae46a2a6c172b3f1b60a8ce26f` | Abort build |
| **Gate 1** | A (BTC) | Live loopback TCP Stratum V1 (`mining.configure` BIP-320 -> `mining.submit`) achieves `accepted >= 8` and **`rejected == 0`** | Abort build |
| **Gate 2** | B (ARX) | Blind `T1 >= 95%`, `T2 >= 96%`, 64-bit full round `>= 90%`, 2-sided R25 bubble `== 100%` exact FIPS 180-4 | Reject patch |
| **Gate 3** | C (QEC) | Gross Code $W=6$ continuous $R=100$ and $R=12$ runs achieve **`syn_viol == 0`** and `log_err == 0` at $p \le 0.002$ | Reject patch |
| **Gate 4** | All | Receipt appended to `iterations/history.jsonl` with explicit delta vs. prior iteration | Do not promote |

---

## 5. Phased Autonomous Execution Plan (`v41 -> v44`)

### Phase 1 (`v41`): Bare-Metal Qualification & CUDA `sm_120` Activation (`DEVn-1` & `Zenbook`)
1. Extract `jtech_unified_platform_v40.zip` and run:
   ```bash
   bash qualify_bare_metal.sh
   ```
2. Capture bare-metal baseline in `iterations/history.jsonl` (record exact multi-core AVX-512 MH/s, multi-core Gross Code $R=12$ µs/round, and `Zenbook` ARM64 NEON parity).
3. On `DEVn-1`, verify `build/libbtc_worker_cuda.so` against Gate 0 and Gate 1 by loading it inside `framework.py` (`C11AVX512MidstateMethod("build/libbtc_worker_cuda.so")`), tuning grid/block occupancy on `sm_120` for maximum GH/s with `rejected == 0`.
4. **Promotion Criterion:** Live CUDA `sm_120` worker passes Gate 0 & Gate 1 with `0` rejected shares and logs bare-metal multi-core QEC latency `< 5 µs/round` at $p = 0.001$.

### Phase 2 (`v42`): Single-Shot Active-Cluster Tier-2/Tier-3 QEC + Warp-Batched CUDA Relay-BP
1. Keep **v39's contiguous CSR scan** for 16-stream lockstep Tier-1 BP (do not regress prefetching).
2. Apply **active-cluster subgraph pruning strictly inside single-shot Tier-2 (`decode_w6_tier2_relay_16lanes`) and Tier-3 (`osd0_fallback_w6_sparse`)**, where only 1 stream is active (16x sparser than the 16-stream union).
3. Port `gross_w6_r12_memory_v39.c` Tier-1/Tier-2 to **`qec_realtime/gross_qec_cuda_sm120.cu`** (1 warp = 16–32 parallel streams or disordered Relay-BP legs in shared memory) and cross-validate `.stim` / `.dem` against `stim` + `pymatching` / `ldpc` (`bposd`).
4. **Promotion Criterion:** `syn_viol == 0`, `log_err == 0` on 24,576 $R=12$ rounds at $p \le 0.002$, and **>= 2x latency reduction** over `v41` bare-metal CPU baseline.

### Phase 3 (`v43`): Schedule-Coupled 2-Sided Local-Collision Bubble + Multi-Round Rebound Search
1. In `methods_arx/sha256_2sided_bubble_v40.c`, couple the 2-sided closed 256-bit bubble (`S_16 -> S_25`) with the **exact FIPS 180-4 message-schedule recurrence** `W[t] = W[t-16] + sigma0(W[t-15]) + W[t-7] + sigma1(W[t-2])` using our **v34/v37 Telemetry-Beacon Beam-4 + 32x32 GF(2) Snap** to minimize schedule discrepancy across `W[17..24]`.
2. Port `sha256_telemetry_beam_v34.c` into **`methods_arx/arx_relay_cuda_sm120.cu`** (running 4,096+ concurrent 32-thread warps on `DEVn-1` or rent-by-the-hour H100/B200) to search for valid semi-free-start differential trails across **Rounds 24–32**.
3. **Promotion Criterion:** Every candidate semi-free-start pair is independently verified bit-exact by Python FIPS 180-4 with statistically significant ($> 5\sigma$) or exact zero-difference match at target round $R^* > 25$.

### Phase 4 (`v44`): Unified Distributed Fleet Orchestrator (`DEVn-1` + `LapBeast` + `Zenbook`)
1. Expose a lightweight TCP/JSON work-slice dispatcher in `btc_stratum/framework.py` (`DISTRIBUTED_WORKER_MODE`) so `DEVn-1` (GPU), `LapBeast` (AVX-512), and `Zenbook` (ARM64 NEON/unified memory) pull work slices concurrently and stream verified shares/receipts back to one HMAC-SHA256 `sheaf_verify.Ledger`.
2. Target our pending `gf2_8_bilinear_rank23_probe.wcnf` (`104k` lines) with the CUDA/AVX-512 Disordered Relay-BP + GF(2) Snap engine to hunt sub-23-Toffoli $\mathbb{F}_{2^8}$ decompositions for the `ftqc_stack/kernels/` library.

---

## 6. Agent Startup Checklist (First 60 Seconds on Target Machine)

```bash
unzip jtech_unified_platform_v40.zip
cd jtech_unified_v40
bash qualify_bare_metal.sh
tail -n 5 iterations/history.jsonl
```

Report the exact output of `iterations/history.jsonl` and any `nvcc` / ARM64 build logs before modifying any source file.
