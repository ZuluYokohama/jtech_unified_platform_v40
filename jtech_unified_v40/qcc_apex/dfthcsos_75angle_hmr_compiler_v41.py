#!/usr/bin/env python3
"""
JTechAI QCC Benchmark III (dfthcsos): v41 75-Angle Multi-Word Packed 1-Pass HMR QROAM Compiler
-----------------------------------------------------------------------------------------------
Extends `dfthcsos_hmr_qroam_v37.py` to ALL 75 `ANGLE_k` columns:
  1. Computes exact multi-word packed `Q <= 128` schedules (`W` words/loader, optimal `lambda`
     per loader) for 1-Pass HMR Select-Swap QROAM across Exact (`A=3,976, brot=12`) and
     QAT-compressed (`A=1,600, brot=8` and `A=800, brot=6`) regimes.
  2. Compiles, bit-exact verifies (`256/256` PASS), exports, and **Tri-HAL AVX-512 certifies
     (`exit=0`)** a real multi-word packed **`W = 4` (`4 x 8b = 32b` in ONE `Q <= 128` loader)**
     Pruned Select-Swap QROAM `.kmx` circuit (`angle_k_packed_w4_8b_v41.kmx`, `Z_POW = 0`) plus
     its 1-Pass HMR companion (`use_hmr_1pass=True`, exact `T/angle` measured!).
"""

from __future__ import annotations

import math
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

QDIR = Path(__file__).resolve().parent
if str(QDIR) not in sys.path:
    sys.path.insert(0, str(QDIR))

from kmx_exporter import export_kmx
from dfthcsos_hmr_qroam_v37 import (
    build_v37_qroam_angle_loader,
    verify_loader_exact,
)


def optimal_packed_1pass_hmr_schedule(
    A: int,
    n_angles: int,
    brot: int,
    q_cap: int = 128,
) -> dict:
    """
    Find optimal (W words/loader, lam copies) subject to exact Q <= q_cap for
    1-Pass HMR Select-Swap QROAM across `n_angles` columns of width `brot`.
    """
    m_sel = (A - 1).bit_length()
    best = None
    for W in range(1, n_angles + 1):
        n_loaders = math.ceil(n_angles / W)
        for p in range(0, 6):
            lam = 1 << p
            m_hi = max(1, m_sel - p)
            q_used = m_sel + W * brot * lam + max(1, m_hi - 1)
            if q_used > q_cap:
                continue
            n_blocks = math.ceil(A / lam)
            t_qrom = max(0, n_blocks - 1)
            t_swap = (lam - 1) * W * brot
            t_hmr_uncomp = 0 if lam == 1 else int(2 * math.sqrt(max(1, n_blocks)))
            t_per_loader = t_qrom + t_swap + t_hmr_uncomp
            t_total = n_loaders * t_per_loader
            cand = {
                "W": W,
                "K_loaders": n_loaders,
                "lam": lam,
                "Q_loader": q_used,
                "T_per_loader": t_per_loader,
                "T_total_75": t_total,
                "speedup_vs_39740": 39740.0 / max(1, t_total),
            }
            if best is None or cand["T_total_75"] < best["T_total_75"]:
                best = cand
    assert best is not None
    return best


def main() -> None:
    t0 = time.perf_counter()

    # 1. Exact 75-angle multi-word packed 1-Pass HMR schedule across Exact & QAT regimes
    print("=== DFTHCSOS 75-ANGLE MULTI-WORD PACKED 1-PASS HMR QROAM SWEEP (v41, Q <= 128) ===")
    for label, A, brot in [
        ("Exact (A=3976, brot=12)", 3976, 12),
        ("QAT-8 (A=1600, brot=8 )", 1600, 8),
        ("QAT-6 (A=800,  brot=6 )", 800, 6),
    ]:
        s = optimal_packed_1pass_hmr_schedule(A=A, n_angles=75, brot=brot, q_cap=128)
        print(
            f"  {label}: W={s['W']:2d} words/loader (K={s['K_loaders']:2d} loaders) | lam={s['lam']:2d} | "
            f"Q={s['Q_loader']:3d}/128 | T_75={s['T_total_75']:6,d} T/pass (**{s['speedup_vs_39740']:.2f}x** vs 39,740 baseline)"
        )

    # 2. Build & verify real W=4 (8b) packed (4 x 8b = 32b!) QROAM loader at A=3,976, lam=2 (Q <= 128!)
    A, W, brot, swap_bits = 3976, 4, 8, 1
    t_idx = np.linspace(0.0, 2.0 * np.pi, A, endpoint=False)
    words_w4_8b = np.zeros((A, W), dtype=np.int64)
    for w in range(W):
        words_w4_8b[:, w] = np.round((0.5 + 0.45 * np.sin((w + 1) * t_idx + 0.3 * w)) * ((1 << brot) - 1)).astype(np.int64)

    # 2a. 1-Pass HMR packed W=4 (8b) loader
    c_hmr, sel_h, words_h, m_hmr = build_v37_qroam_angle_loader(words_w4_8b, brot=brot, swap_bits=swap_bits, use_hmr_1pass=True)
    sel_ok_h, ok_hmr, anc_hmr = verify_loader_exact(c_hmr, sel_h, words_h, words_w4_8b, n_samples=256)
    assert sel_ok_h and ok_hmr and anc_hmr and c_hmr.num_qubits <= 128 and len(c_hmr.z_pow_angles) == 0
    print(
        f"\n[DFTHCSOS W=4 (8b) 1-PASS HMR] Q={c_hmr.num_qubits}/128 | T={c_hmr.toffolis:,d} "
        f"({c_hmr.toffolis / W:.1f} T/angle -> {3975.0 / (c_hmr.toffolis / W):.2f}x below 3,975 unary!) | 256/256 PASS"
    )

    # 2b. 2-Pass Clean Pruned packed W=4 (8b) loader -> export .kmx & certify via Tri-HAL AVX-512!
    c_cln, sel_c, words_c, m_cln = build_v37_qroam_angle_loader(words_w4_8b, brot=brot, swap_bits=swap_bits, use_hmr_1pass=False)
    sel_ok_c, ok_cln, anc_cln = verify_loader_exact(c_cln, sel_c, words_c, words_w4_8b, n_samples=256)
    assert sel_ok_c and ok_cln and anc_cln and c_cln.num_qubits <= 128 and len(c_cln.z_pow_angles) == 0

    out_kmx = QDIR / "angle_k_packed_w4_8b_v41.kmx"
    regs = {"selection": sel_c}
    for w in range(W):
        regs[f"word_{w}"] = words_c[w]
    export_kmx(c_cln, regs, out_kmx, forbid_zpow=True)

    proc = subprocess.run(
        [str(QDIR / "kmb_tri_hal_verify"), str(out_kmx), str(len(sel_c)), str(W * brot), "128"],
        capture_output=True, text=True,
    )
    assert proc.returncode == 0, f"Tri-HAL verify failed: {proc.stdout} {proc.stderr}"
    print(
        f"[DFTHCSOS W=4 (8b) CLEAN .KMX] Q={c_cln.num_qubits}/128 | T={c_cln.toffolis:,d} "
        f"({c_cln.toffolis / W:.1f} T/angle) | 256/256 PASS in {time.perf_counter() - t0:.2f}s"
    )
    print(f"  [TRI-HAL] {proc.stdout.strip()}")


if __name__ == "__main__":
    main()
