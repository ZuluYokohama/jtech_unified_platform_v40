# JTechAI v35 External Compute Fleet Integration (`DEVn-1` / `LapBeast` / `Zenbook`)

This framework exposes a clean `Mode / Source / Method` boundary so you can test locally
against `StratumV1PoolEmulator` and then drop in external high-throughput compute backends
without changing a single line of the Stratum V1 protocol or V&V verification layer:

1. **x86_64 AVX-512 (`DEVn-1` / `LapBeast`):**
   ```bash
   gcc -O3 -march=native -fopenmp -shared -fPIC btc_sha256d_avx512_worker.c -o libbtc_worker.so
   ```
2. **ARM64 NEON (`Zenbook` / Snapdragon X1P):**
   ```bash
   gcc -O3 -mcpu=native -fopenmp -shared -fPIC btc_sha256d_avx512_worker.c -o libbtc_worker.so
   ```
3. **Blackwell RTX 5070 `sm_120` CUDA Drop-In (`Method` ABI):**
   Implement the exact same C symbol:
   ```c
   int btc_scan_midstate_range(
       const uint8_t header80[80], uint32_t nonce_start, uint32_t count,
       int min_leading_zero_bits, int n_threads,
       uint32_t *out_nonces, int max_out, double *elapsed_ms_out
   );
   ```
   Compile with `nvcc -O3 -arch=sm_120 -shared -Xcompiler -fPIC btc_cuda_sm120.cu -o libbtc_worker.so`
   and pass `so_path="libbtc_worker.so"` to `C11AVX512MidstateMethod` — all Stratum V1 TCP
   handshakes, BIP-320 version-rolling, share submission, and HMAC-SHA256 V&V receipts run unchanged!
