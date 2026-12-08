---
name: jtech-fleet-dispatch
description: >-
  Manage Track A stable C ABI workers, Phase 4 DISTRIBUTED_WORKER_MODE TCP/JSON
  work-slice dispatching, and HMAC-SHA256 sheaf_verify.Ledger verification. Use when
  integrating new compute backends or running distributed fleet tests.
---

# JTechAI Fleet C ABI & Distributed Dispatch Runbook

## Stable C ABI Contract (`btc_stratum/`)
Every Track A backend (`.dll` / `.so`) must export:
- `void btc_sha256d_header(const uint8_t header80[80], uint8_t hash32_out[32]);`
- `int btc_scan_midstate_range(const uint8_t header80[80], uint32_t nonce_start, uint32_t count, int min_leading_zero_bits, int n_threads, uint32_t *out_nonces, int max_out, double *elapsed_ms_out);`

## Verification Checklist
1. Run `.\jtech_unified_v40\.venv\Scripts\python.exe .\jtech_unified_v40\btc_stratum\test_distributed_fleet.py` to test concurrent `zenbook.oryon_cpu` + `zenbook.adreno_opencl` workers pulling slices from `DistributedSliceDispatcher` and submitting to `StratumV1PoolEmulator` with `rejected == 0`.
2. Verify signed receipts with `sheaf_verify.verify_chain(ledger_path, key)`.
