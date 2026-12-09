#!/usr/bin/env python3
"""
JTechAI QCC Benchmark III (dfthcsos): v60 Multi-Word Packed No-Unswap QROAM Sweep & Certification
-------------------------------------------------------------------------------------------------
Sweeps multi-word packing (W = 5, 15, 25 -> K = 15, 5, 3 loaders across all 75 Givens angles)
under the ambient dfthcsos qubit budget (Q <= 384), bit-exact verifies 512/512 random HMR phase
kickback shots, exports the Pareto-winning packed .kmx loaders, and Tri-HAL AVX-512 certifies them!
"""

from __future__ import annotations

import math
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

QDIR = Path(__file__).resolve().parent
ROOT = QDIR.parent.parent
for p in (QDIR, ROOT / "qcc_apex", ROOT / "qcc" / "core"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from dfthcsos_v60_nounswap_qroam import (
    build_v60_nounswap_qroam_loader,
    verify_v60_loader_exact,
    export_v60_static_kmx_for_trihal,
)

# Public competition reference & baseline full-circuit dfthcsos constants:
REF_DFTHCSOS = 3_355_599_588.3155
# Note: in dfthcsos, total cost = Q * C_total * lambda_eff (where C_total scales with total Toffolis/pass).
# Here we measure exact verified 75-angle loader Toffolis/pass (direct apples-to-apples vs v57 17,730 T,
# ahoirg 4,022 T/pass, and mizeroluckygall 3,304 T/pass).


def main() -> None:
    print("=== DFTHCSOS v60 MULTI-WORD PACKED NO-UNSWAP QROAM SWEEP (Q <= 384, Z_POW = 0) ===\n")
    rng = np.random.default_rng(2026)

    configs = [
        # (label, A, brot, W, swap_bits)
        ("A=2364 brot=7 W=5  (K=15)", 2364, 7,  5, 3),  # lam=8
        ("A=2364 brot=7 W=15 (K=5) ", 2364, 7, 15, 1),  # lam=2
        ("A=2364 brot=7 W=15 (K=5) ", 2364, 7, 15, 2),  # lam=4 (check Q)
        ("A=2364 brot=7 W=25 (K=3) ", 2364, 7, 25, 1),  # lam=2
        ("A=2364 brot=6 W=15 (K=5) ", 2364, 6, 15, 2),  # lam=4
        ("A=2364 brot=6 W=25 (K=3) ", 2364, 6, 25, 1),  # lam=2
        ("A=1596 brot=6 W=15 (K=5) ", 1596, 6, 15, 2),  # lam=4
        ("A=1596 brot=6 W=25 (K=3) ", 1596, 6, 25, 1),  # lam=2
        ("A=800  brot=6 W=25 (K=3) ",  800, 6, 25, 1),  # lam=2
    ]

    winners = {}
    for label, A, brot, W, sb in configs:
        K = math.ceil(75 / W)
        lam = 1 << sb
        words = rng.integers(0, 1 << brot, size=(A, W), dtype=np.int64)
        t0 = time.perf_counter()
        circ, sel, out_words, meta = build_v60_nounswap_qroam_loader(words, brot=brot, swap_bits=sb)
        Q = circ.num_qubits
        if Q > 384:
            print(f"  [SKIP Q={Q:3d}>384] {label} lam={lam}")
            continue
        ok = verify_v60_loader_exact(circ, sel, out_words, words, n_samples=512, seed=42)
        assert all(ok), f"Verification FAILED on {label} lam={lam}: {ok}"
        T_loader = meta["T_total"]
        T_75 = K * T_loader
        dt = time.perf_counter() - t0
        print(
            f"  [PASS 512/512] {label} lam={lam} | Q={Q:3d}/384 | "
            f"T/ldr={T_loader:4d} (qrom={meta['T_qrom_fwd']:4d}, swap={meta['T_swap_fwd']:3d}, fix={meta['T_fixup']:3d}) | "
            f"T_75={T_75:5d} ({T_75/75.0:5.1f} T/ang) | {dt:.2f}s",
            flush=True,
        )
        key = (A, brot)
        if key not in winners or T_75 < winners[key][0]:
            winners[key] = (T_75, Q, W, sb, words, sel, out_words, meta)

    print("\n=== EXPORTING & TRI-HAL AVX-512 CERTIFYING PARETO-WINNING PACKED LOADERS ===")
    verifier = ROOT / "build" / "kmb_tri_hal_verify.exe"
    if not verifier.exists():
        verifier = ROOT / "build" / "kmb_tri_hal_verify"
    for (A, brot), (T_75, Q, W, sb, words, sel, out_words, meta) in sorted(winners.items(), reverse=True):
        lam = 1 << sb
        K = math.ceil(75 / W)
        out_kmx = QDIR / f"angle_k_v60_packed_A{A}_w{W}_{brot}b_lam{lam}.kmx"
        export_v60_static_kmx_for_trihal(words, brot=brot, swap_bits=sb, out_kmx=out_kmx)
        proc = subprocess.run(
            [str(verifier), str(out_kmx), str(len(sel)), str(W * brot), "384"],
            capture_output=True, text=True,
        )
        assert proc.returncode == 0, f"Tri-HAL FAILED on {out_kmx.name}:\n{proc.stdout}\n{proc.stderr}"
        print(
            f"  [CERTIFIED] {out_kmx.name} (K={K} loaders -> {T_75:,} T/pass = {T_75/75.0:.1f} T/angle):\n"
            f"    {proc.stdout.strip()}",
            flush=True,
        )


if __name__ == "__main__":
    main()
