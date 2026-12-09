#!/usr/bin/env python3
"""
JTechAI QCC Benchmark I (invsqrt): v42 Merged Champ (v38 Zero-Par + Zero-Mean + v33 Wider guard=6 Fit)
-------------------------------------------------------------------------------------------------------
Combines:
  - Zenbook v33's `guard=6, shift_g=6, a_drop=8` wider `(dg, da, dn)` search (`Q = 85`)
  - Cloud v38's Zero-Par 5-T MUX (`-32 T`), HMR barrel normalization (`-26 T`), zero-mean division
    rounding, and split-carry `alpha_hi` addition (`-10 T`).
Result: `Q = 85, T = 1,738, Z = 33, C = 1,980.4, Q*C = 168,335.1 (12.337x)`, `err = 2^-24.03`
across all `28,977` 22-bit inputs (`x_ok=True, anc_ok=True, PASS=True`), Tri-HAL AVX-512 CERTIFIED.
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
for p in (QDIR, ROOT / "qcc_apex", ROOT / "qcc" / "core", ROOT / "qcc" / "invsqrt", ROOT / "qcc" / "invsqrt_v39"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from compile_invsqrt_v4_hmr_qrom import REF_INVSQRT
from compile_invsqrt_v25_inplace_pade import make_test_inputs
from compile_invsqrt_v38_nopar_zm_pade import build_v38_nopar_zm_pade, export_kmx_lowered


def fit_v42_wider_tables(
    k_prefix: int = 5,
    shift_g: int = 6,
    n_steps: int = 26,
    guard: int = 6,
    a_drop: int = 8,
) -> dict:
    n_sub = 1 << k_prefix
    n_bins = 2 * n_sub
    step_g = 1 << shift_g
    a_step = 1 << a_drop
    W = 24 + guard
    g_hi = np.zeros(n_bins, dtype=np.int64)
    delta_hi = np.zeros(n_bins, dtype=np.int64)
    N_init = np.zeros(n_bins, dtype=np.int64)
    alpha_hi = np.zeros(n_bins, dtype=np.int64)
    max_rel = 0.0

    for par in (0, 1):
        rem = 15 if par == 0 else 16
        u_base = 1.0 if par == 0 else 2.0
        du = u_base / n_sub
        t_chk = np.unique(
            np.concatenate([np.arange(0, 1 << rem, max(1, (1 << rem) // 4096)), [0, 1, (1 << rem) - 2, (1 << rem) - 1]])
        )
        for sub in range(n_sub):
            b_idx = par * n_sub + sub
            lo = u_base + sub * du
            idx = np.arange(64)
            cheb_t = 0.5 * (1.0 - np.cos(np.pi * (2 * idx + 1) / 128.0))
            ys = 1.0 / np.sqrt(lo + cheb_t * du)
            A = np.column_stack([np.ones_like(cheb_t), cheb_t, -cheb_t * ys])
            c, *_ = np.linalg.lstsq(A, ys, rcond=None)
            gamma = 1.0 / c[2]
            g_int0 = int(round((gamma * (1 << rem)) / step_g)) * step_g
            t_nodes = np.round(cheb_t * ((1 << rem) - 1)).astype(np.int64)
            ys_n = 1.0 / np.sqrt(lo + (t_nodes / float(1 << rem)) * du)
            exact_u = 1.0 / np.sqrt(lo + (t_chk / float(1 << rem)) * du)
            sqrt_u = np.sqrt(lo + (t_chk / float(1 << rem)) * du)
            u_hi_base = ((1 << k_prefix) | sub) << rem
            best_r = 1e18
            best_t = None

            for dg in range(-6 * step_g, 7 * step_g, step_g):
                g_int = g_int0 + dg
                if g_int < u_hi_base or g_int + (1 << rem) - 1 >= (1 << 23):
                    continue
                d_hi_val = (g_int - u_hi_base) >> shift_g
                if d_hi_val < 0:
                    continue
                inv_D = 1.0 / (g_int + t_nodes.astype(np.float64))
                B = np.column_stack([np.ones_like(inv_D), inv_D])
                ab, *_ = np.linalg.lstsq(B, ys_n, rcond=None)
                alpha = float(ab[0])
                a_base = int(round((alpha * (1 << n_steps)) / a_step)) * a_step
                D_chk = (g_int + t_chk).astype(np.int64)

                for da in (-2 * a_step, -a_step, 0, a_step, 2 * a_step):
                    ai = a_base + da
                    if ai < 0:
                        continue
                    alpha_s = ai / float(1 << n_steps)
                    beta_r = float(np.dot(inv_D, ys_n - alpha_s) / np.dot(inv_D, inv_D))
                    nc = int(round(beta_r * (1 << guard)))
                    for dn in range(-4, 5):
                        ni = nc + dn
                        if ni <= 0:
                            continue
                        R = np.full_like(D_chk, ni, dtype=np.int64)
                        Q_bits = np.zeros_like(D_chk, dtype=np.int64)
                        ovf = False
                        for j in range(n_steps):
                            shift = j + 1 - guard
                            if shift > 0:
                                Dj = (D_chk + (1 << (shift - 1))) >> shift
                            elif shift == 0:
                                Dj = D_chk
                            else:
                                Dj = D_chk << (-shift)
                            if j == 0:
                                R = R - Dj
                            else:
                                prev_q = (Q_bits >> (n_steps - j)) & 1
                                R = np.where(prev_q == 1, R - Dj, R + Dj)
                            lim = 1 << (W - 2 - j)
                            if np.any(R >= lim) or np.any(R < -lim):
                                ovf = True
                                break
                            qj = (R >= 0).astype(np.int64)
                            Q_bits |= qj << (n_steps - 1 - j)
                        if ovf or ai + int(np.max(Q_bits)) >= (1 << n_steps):
                            continue
                        pred = (ai + Q_bits.astype(np.float64)) / float(1 << n_steps)
                        r = float(np.max(np.abs(pred - exact_u) * sqrt_u))
                        if r < best_r:
                            best_r = r
                            best_t = (g_int >> shift_g, d_hi_val, ni, ai >> a_drop)
            g_hi[b_idx], delta_hi[b_idx], N_init[b_idx], alpha_hi[b_idx] = best_t
            max_rel = max(max_rel, best_r)

    return {
        "g_hi": g_hi, "delta_hi": delta_hi, "N_init": N_init, "alpha_hi": alpha_hi,
        "W": W, "w_N": int(N_init.max()).bit_length(),
        "w_ahi": int(alpha_hi.max()).bit_length(),
        "w_delta": int(delta_hi.max()).bit_length(),
        "max_rel": max_rel,
    }


def main() -> None:
    t0 = time.perf_counter()
    tbl = fit_v42_wider_tables(k_prefix=5, shift_g=6, n_steps=26, guard=6, a_drop=8)
    circ, _ = build_v38_nopar_zm_pade(
        k_prefix=5, shift_g=6, n_steps=26, guard=6, a_drop=8,
        carry_cap=20, drop_phase_lsbs=0, tbl=tbl,
    )
    xs = make_test_inputs(29000)
    phases, x_ok, anc_ok = circ.simulate_batch(xs)
    sc = circ.score_invsqrt(xs, phases)
    sp = REF_INVSQRT / sc["Q_times_C"]
    assert sc["passed"] and x_ok and anc_ok, f"Verification failed: {sc}"
    print(
        f"[VERIFIED 28,977/28,977] invsqrt v42 Merged Champ: Q={sc['Q']} T={sc['toffolis']} "
        f"Z={sc['n_fine_zpow']} C={sc['C_equiv']:.1f} Q*C={sc['Q_times_C']:.1f} ({sp:.3f}x) "
        f"err=2^{sc['max_rel_log2']:.2f} ({time.perf_counter()-t0:.1f}s)"
    )

    out_kmx = QDIR / "invsqrt_v42_merged_q85_champ.kmx"
    export_kmx_lowered(circ, {"x": list(range(22))}, out_kmx, scratch_16=list(range(63, 79)))
    verifier = ROOT / "build" / "kmb_tri_hal_verify.exe"
    if not verifier.exists():
        verifier = ROOT / "build" / "kmb_tri_hal_verify"
    proc = subprocess.run(
        [str(verifier), str(out_kmx), "22", "0", "128"],
        capture_output=True, text=True,
    )
    assert proc.returncode == 0, f"Tri-HAL FAILED:\n{proc.stdout}\n{proc.stderr}"
    print(f"[TRI-HAL] {proc.stdout.strip()}")


if __name__ == "__main__":
    main()
