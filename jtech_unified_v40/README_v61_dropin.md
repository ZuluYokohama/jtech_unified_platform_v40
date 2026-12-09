# JTechAI QCC v61 Zenbook Drop-In Pack

Drop this archive into your `jtech_unified_v40` root (after `git push origin main` on `b375ebe`), then run:

```powershell
powershell -ExecutionPolicy Bypass -File .\verify_v61_dropin.ps1
```

## Included Certified Kernels (5/5 Tri-HAL CERTIFIED, `anc_clean=1, dirty=0`)

1. **`invsqrt` All-Time Champion (`v42` Merged)** — `qcc/invsqrt_v39/invsqrt_v42_merged_q85_champ.kmx`
   - Compiler: `qcc/invsqrt_v39/compile_invsqrt_v42_merged_champ.py`
   - Score: **`Q = 85/128, T = 1,726 (.kmx) / 1,738 (py), Z_POW = 33, C = 1,980.4, Q*C = 168,335.1 (12.337x)`**
   - Verification: `28,977/28,977` inputs `PASS=True` (`err = 2^-24.03`), `x_ok=True, anc_ok=True`

2. **`dfthcsos` v60 Multi-Word Packed No-Unswap QROAM (`W=25, K=3, lam=2, Z_POW=0`)**
   - Compiler & Sweep: `qcc/dfthcsos/dfthcsos_v60_nounswap_qroam.py`, `qcc/dfthcsos/dfthcsos_v60_multiword_sweep.py`
   - `qcc/dfthcsos/angle_k_v60_packed_A2364_w25_7b_lam2.kmx` (`Q=372/384, T=1,474/ldr -> 4,422 T/pass`)
   - `qcc/dfthcsos/angle_k_v60_packed_A2364_w25_6b_lam2.kmx` (`Q=322/384, T=1,449/ldr -> 4,347 T/pass`)
   - `qcc/dfthcsos/angle_k_v60_packed_A1596_w25_6b_lam2.kmx` (`Q=320/384, T=1,033/ldr -> 3,099 T/pass`)
   - `qcc/dfthcsos/angle_k_v60_packed_A800_w25_6b_lam2.kmx`  (`Q=318/384, T=603/ldr   -> 1,809 T/pass`)
