---
name: jtech-vv-iteration
description: >-
  Run closed-loop JTechAI Unified Platform builds, Gate 0-4 V&V verification,
  history.jsonl delta comparisons, and regression rollbacks on Windows ARM64 or WSL2.
  Use when building targets, running run_iteration_loop.py, qualifying silicon,
  or promoting/reverting an iteration.
---

# JTechAI Closed-Loop V&V & Regression Guard

## Steps
1. **Build native targets:**
   - Windows ARM64 (Restricted PS 5.1 policy safe): `powershell -ExecutionPolicy Bypass -File .\jtech_unified_v40\build_win_arm64.ps1`
   - Full qualification wrapper: `powershell -ExecutionPolicy Bypass -File .\jtech_unified_v40\qualify_zenbook.ps1 -IterTag <tag> -Backend hybrid -QecBin v39 -Threads 8`
   - WSL2 Linux ARM64 parity: `wsl -d Ubuntu -- bash -lc "cd /mnt/c/Users/Deving-1/Documents/Warp_speed_1/jtech_unified_platform_v40/jtech_unified_v40 && bash build_all.sh"`
2. **Dry-run Gate 0-4 check before logging:**
   ```powershell
   .\jtech_unified_v40\.venv\Scripts\python.exe .\jtech_unified_v40\run_iteration_loop.py --iter test_check --backend cpu --threads 8 --dry-run
   ```
3. **Verify all numeric gates pass:**
   - Gate 0: Genesis Block #0 exact hash + `count=37` differential check.
   - Gate 1: Stratum V1 loopback `accepted >= 8` and `rejected == 0`.
   - Gate 2: `T1 >= 95%`, `T2 >= 96%`, `v37 64-bit >= 90%`, `v40 R25 bubble == 100%`.
   - Gate 3: `W=6` `R=100` (`p=0.002`) and `R=12` (`p=0.001, 0.002`) achieve `syn_viol == 0`, `log_err == 0`, and `t1_16way + t2_relay + t3_osd > 0`.
4. **Promote or reject (Rule 2):**
   - Compare against prior same-host/same-backend entry in `jtech_unified_v40/iterations/history.jsonl`.
   - If faster/better and all gates pass, re-run without `--dry-run` using the target `--iter <tag>`.
   - If slower or any gate fails, revert with `git checkout -- <file>` or keep opt-in behind a flag.
