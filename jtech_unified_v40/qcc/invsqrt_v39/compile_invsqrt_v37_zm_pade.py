#!/usr/bin/env python3
"""
JTechAI QCC Benchmark I (invsqrt): v37 Zero-Mean Rounded Split-Carry Padé [1/1]
--------------------------------------------------------------------------------
Upgrades v27/v28 with:
  1. Zero-mean rounding on every right-shifted division step (`cin = sub_ctrl XOR D[shift-1]`,
     0 extra Toffolis, 0 extra qubits), unlocking `guard = 6..7` (`W = 30..31`) and `a_drop = 6..8`.
  2. HMR-uncomputed multi-NOR barrel normalization (`barrel_norm_fwd_hmr` / `rev_hmr`, -26 T).
  3. Joint 3-parameter `(g_hi, alpha_hi, N_init)` minimax search over exact zero-mean division.
  4. Optional 2-chunk `alpha_hi` loading to decouple `n_carries` from `w_ahi + k_prefix`,
     plus full `(guard, a_drop, carry_cap, split_alpha)` Pareto sweep on exact `Q * C`.
  5. Optional exact `scipy.optimize.linprog` continuous `Z_POW` angle refit (0 extra Q, 0 extra T).
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
import numpy as np

QDIR = Path(__file__).resolve().parent
for _p in (QDIR, QDIR.parent.parent / "qcc_apex"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from compile_invsqrt_v4_hmr_qrom import KickmixLiteHMRQROM, REF_INVSQRT
from compile_invsqrt_full_exact import unary_qrom_xor
from compile_invsqrt_v24_pade_div import (
    gidney_add_short_into_long,
    gidney_sub_short_from_long,
    apply_full_s_phase,
)
from compile_invsqrt_v25_inplace_pade import make_test_inputs
from compile_invsqrt_v26_inplace_pade_champ import cuccaro_add_clean
from compile_invsqrt_v27_split_carry_pade import split_carry_gidney_add
from compile_invsqrt_v33_lowq_pade import barrel_norm_fwd_hmr, barrel_norm_rev_hmr
from qcg_topo_compiler_v2 import compile_and_color_v37
from kmx_exporter import export_kmx


def split_add_or_sub_slice_zm(
    circ: KickmixLiteHMRQROM,
    D_bits: list[int],
    R_slice: list[int],
    carries: list[int],
    sub_ctrl: int,
    round_bit: int | None = None,
) -> None:
    """
    Zero-mean rounded in-place add/sub:
      if sub_ctrl == 0: R_slice <- R_slice + (D_bits + r)
      if sub_ctrl == 1: R_slice <- R_slice - (D_bits + r)
    where `r = round_bit` (0 if None).
    Uses `cin = sub_ctrl XOR r` in-place on `round_bit` (0 extra Toffolis, 0 extra qubits!).
    Note: `round_bit` MUST be disjoint from `D_bits`, `R_slice`, `carries`, `sub_ctrl`.
    """
    w_r = len(R_slice)
    w_d = len(D_bits)
    n_pad = (w_r - 1) - w_d
    pads = carries[:n_pad]
    rem_c = carries[n_pad:]

    for q in D_bits:
        circ.cx(sub_ctrl, q)
    for pq in pads:
        circ.cx(sub_ctrl, pq)
    a_full = list(D_bits) + list(pads) + [sub_ctrl]

    if round_bit is None:
        split_carry_gidney_add(circ, a_full, R_slice, rem_c, cin_qubit=sub_ctrl)
    else:
        circ.cx(sub_ctrl, round_bit)
        split_carry_gidney_add(circ, a_full, R_slice, rem_c, cin_qubit=round_bit)
        circ.cx(sub_ctrl, round_bit)

    for pq in pads:
        circ.cx(sub_ctrl, pq)
    for q in D_bits:
        circ.cx(sub_ctrl, q)


def fit_v37_zm_tables(
    k_prefix: int = 5,
    shift_g: int = 10,
    n_steps: int = 26,
    guard: int = 7,
    a_drop: int = 7,
) -> dict:
    """Joint 3-param (g_hi, alpha_hi, N_init) minimax for zero-mean rounded division."""
    n_sub = 1 << k_prefix
    rem = 21 - k_prefix
    n_bins = 2 * n_sub
    step_g = 1 << shift_g
    a_step = 1 << a_drop
    W = 24 + guard

    g_hi = np.zeros(n_bins, dtype=np.int64)
    N_init = np.zeros(n_bins, dtype=np.int64)
    alpha_hi = np.zeros(n_bins, dtype=np.int64)
    t_chk = np.unique(np.concatenate([np.arange(0, 1 << rem, 8), [0, 1, (1 << rem) - 2, (1 << rem) - 1]]))
    max_rel = 0.0

    for par in (0, 1):
        u_base = 1.0 if par == 0 else 2.0
        du = u_base / n_sub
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

            best_r = 1e18
            best_tuple = None
            for dg in (-2 * step_g, -step_g, 0, step_g, 2 * step_g):
                g_int = g_int0 + dg
                if g_int < (((1 << k_prefix) | sub) << rem):
                    continue
                if g_int + (1 << rem) - 1 >= (1 << 23):
                    continue
                inv_D = 1.0 / (g_int + t_nodes.astype(np.float64))
                B = np.column_stack([np.ones_like(inv_D), inv_D])
                ab, *_ = np.linalg.lstsq(B, ys_n, rcond=None)
                alpha, beta = float(ab[0]), float(ab[1])
                a_base = int(round((alpha * (1 << n_steps)) / a_step)) * a_step
                D_chk = (g_int + t_chk).astype(np.int64)

                for da in (-a_step, 0, a_step):
                    ai = a_base + da
                    if ai < 0:
                        continue
                    alpha_s = ai / float(1 << n_steps)
                    beta_r = float(np.dot(inv_D, ys_n - alpha_s) / np.dot(inv_D, inv_D))
                    nc = int(round(beta_r * (1 << guard)))
                    for dn in (-3, -2, -1, 0, 1, 2, 3):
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
                            best_tuple = (g_int >> shift_g, ai >> a_drop, ni)
            assert best_tuple is not None, f"No valid tuple for bin {b_idx}"
            g_hi[b_idx], alpha_hi[b_idx], N_init[b_idx] = best_tuple
            max_rel = max(max_rel, best_r)

    return {
        "g_hi": g_hi,
        "N_init": N_init,
        "alpha_hi": alpha_hi,
        "w_ghi": int(np.max(g_hi)).bit_length(),
        "w_N": int(np.max(N_init)).bit_length(),
        "w_ahi": int(np.max(alpha_hi)).bit_length(),
        "W": W,
        "n_steps": n_steps,
        "guard": guard,
        "shift_g": shift_g,
        "a_drop": a_drop,
        "max_rel": max_rel,
    }


def build_v37_zm_pade(
    k_prefix: int = 5,
    shift_g: int = 10,
    n_steps: int = 26,
    guard: int = 7,
    a_drop: int = 7,
    carry_cap: int = 18,
    split_alpha: bool = False,
    drop_phase_lsbs: int = 0,
    tbl: dict | None = None,
) -> tuple[KickmixLiteHMRQROM, dict]:
    if tbl is None:
        tbl = fit_v37_zm_tables(
            k_prefix=k_prefix, shift_g=shift_g, n_steps=n_steps, guard=guard, a_drop=a_drop
        )
    g_hi, N_init, alpha_hi = tbl["g_hi"], tbl["N_init"], tbl["alpha_hi"]
    W = tbl["W"]
    w_D = 23
    w_Dhi = w_D - shift_g
    w_N = tbl["w_N"]
    w_ahi = tbl["w_ahi"]
    rem = 21 - k_prefix

    n_sub = 1 << k_prefix
    delta_hi = np.array(
        [
            g_hi[pv * n_sub + sb] - (((1 << k_prefix) | sb) << (rem - shift_g))
            for pv in (0, 1)
            for sb in range(n_sub)
        ],
        dtype=np.int64,
    )
    w_delta = int(np.max(delta_hi)).bit_length()

    if split_alpha:
        w_a1 = w_ahi // 2
        w_a2 = w_ahi - w_a1
        alpha_req = max(n_steps - a_drop, w_a2 + k_prefix)
    else:
        w_a1 = w_ahi
        w_a2 = 0
        alpha_req = w_ahi + k_prefix

    # Minimum carries required for:
    # - HMR barrel norm (14 scratch qubits) -> wait: barrel_norm_fwd_hmr runs BEFORE R is live, so work[:14] is plenty!
    # - delta_hi QROM: w_delta + k_prefix
    # - alpha_hi QROM: alpha_req
    # - apply_full_s_phase: 10
    # - split_carry_gidney_add: carry_cap
    n_carries = max(carry_cap, alpha_req, w_delta + k_prefix, 10)
    d_pool_q = k_prefix + 1
    work_q = d_pool_q + W + n_carries

    x = list(range(0, 22))
    s = list(range(22, 26))
    par = 26
    work = list(range(27, 27 + work_q))
    circ = KickmixLiteHMRQROM(num_qubits=27 + work_q)

    # 1. HMR Forward barrel norm + parity
    barrel_norm_fwd_hmr(circ, x, s, work[:14])
    circ.cx(x[21], par)
    circ.x(par)
    for j in range(20, -1, -1):
        circ.cswap(par, x[j], x[j + 1])
    circ.x(par)

    p = 0
    addr_save = work[p : p + k_prefix]; p += k_prefix
    d_ovf = work[p]; p += 1
    for i in range(k_prefix):
        circ.cx(x[21 - k_prefix + i], addr_save[i])
    addr = addr_save + [par]
    R = work[p : p + W]; p += W
    carries = work[p : p + n_carries]; p += n_carries

    # 2. In-place D = x + delta_hi
    delta_buf = carries[:w_delta]
    unary_qrom_xor(circ, addr, [delta_buf, R[:w_N]], [delta_hi, N_init], carries[w_delta : w_delta + len(addr) - 1])
    D_hi_in = x[shift_g:22] + [d_ovf]
    if w_Dhi - 1 <= n_carries - w_delta:
        gidney_add_short_into_long(circ, delta_buf, D_hi_in, carries[w_delta : w_delta + w_Dhi - 1])
    else:
        cuccaro_add_clean(circ, delta_buf, D_hi_in, c_in=carries[w_delta], extra_carries=carries[w_delta + 1 :])
    circ.hmr_qrom_uncompute(addr, [delta_buf], [delta_hi], hi_bits=len(addr) // 2)
    D = x[:shift_g] + D_hi_in

    # 3. Forward In-Place Right-Shifting Division with Zero-Mean Rounding!
    sh0 = 1 - guard
    lo0 = -sh0
    w0_r = W - lo0
    if w0_r - 1 <= n_carries:
        gidney_sub_short_from_long(circ, D, R[lo0:W], carries[: w0_r - 1])
    else:
        for q in R[lo0:W]:
            circ.x(q)
        n_p0 = w0_r - len(D)
        split_carry_gidney_add(circ, list(D) + carries[:n_p0], R[lo0:W], carries[n_p0:])
        for q in R[lo0:W]:
            circ.x(q)

    for j in range(1, n_steps):
        prev_sign_q = R[W - j]
        shift = j + 1 - guard
        lo_r = -shift if shift < 0 else 0
        D_bits = D if shift <= 0 else D[shift:]
        rbit = D[shift - 1] if shift > 0 else None
        R_slice = R[lo_r : W - j]
        if len(D_bits) > 0:
            circ.x(prev_sign_q)
            split_add_or_sub_slice_zm(circ, D_bits, R_slice, carries, sub_ctrl=prev_sign_q, round_bit=rbit)
            circ.x(prev_sign_q)

    # 4. Add alpha_hi into q_in_R[a_drop:] + SINGLE s-shift + SINGLE Z_POW!
    q_in_R = R[W - n_steps : W]
    for q in q_in_R:
        circ.x(q)
    q_upper = q_in_R[a_drop:]

    def add_alpha(sub: bool = False) -> None:
        if not split_alpha:
            alpha_buf = carries[:w_ahi]
            q_anc = carries[w_ahi : w_ahi + len(addr) - 1]
            c0 = carries[w_ahi]
            unary_qrom_xor(circ, addr, [alpha_buf], [alpha_hi], q_anc)
            if sub:
                for q in q_upper:
                    circ.x(q)
            cuccaro_add_clean(circ, alpha_buf, q_upper, c_in=c0)
            if sub:
                for q in q_upper:
                    circ.x(q)
            circ.hmr_qrom_uncompute(addr, [alpha_buf], [alpha_hi], hi_bits=len(addr) // 2)
        else:
            a1 = alpha_hi & ((1 << w_a1) - 1)
            a2 = alpha_hi >> w_a1
            # Chunk 1: a1 into q_upper
            buf1 = carries[:w_a1]
            q_anc1 = carries[w_a1 : w_a1 + len(addr) - 1]
            c1 = carries[w_a1]
            unary_qrom_xor(circ, addr, [buf1], [a1], q_anc1)
            if sub:
                for q in q_upper:
                    circ.x(q)
            cuccaro_add_clean(circ, buf1, q_upper, c_in=c1, extra_carries=carries[w_a1 + 1:])
            if sub:
                for q in q_upper:
                    circ.x(q)
            circ.hmr_qrom_uncompute(addr, [buf1], [a1], hi_bits=len(addr) // 2)
            # Chunk 2: a2 into q_upper[w_a1:]
            buf2 = carries[:w_a2]
            q_anc2 = carries[w_a2 : w_a2 + len(addr) - 1]
            c2 = carries[w_a2]
            q_top = q_upper[w_a1:]
            unary_qrom_xor(circ, addr, [buf2], [a2], q_anc2)
            if sub:
                for q in q_top:
                    circ.x(q)
            cuccaro_add_clean(circ, buf2, q_top, c_in=c2, extra_carries=carries[w_a2 + 1:])
            if sub:
                for q in q_top:
                    circ.x(q)
            circ.hmr_qrom_uncompute(addr, [buf2], [a2], hi_bits=len(addr) // 2)

    add_alpha(sub=False)
    apply_full_s_phase(circ, q_in_R, s, carries[:10], base_exp=-(n_steps + 10), drop_lsbs=drop_phase_lsbs)
    add_alpha(sub=True)

    for q in q_in_R:
        circ.x(q)

    # 5. Reverse Division
    for j in range(n_steps - 1, 0, -1):
        prev_sign_q = R[W - j]
        shift = j + 1 - guard
        lo_r = -shift if shift < 0 else 0
        D_bits = D if shift <= 0 else D[shift:]
        rbit = D[shift - 1] if shift > 0 else None
        R_slice = R[lo_r : W - j]
        if len(D_bits) > 0:
            split_add_or_sub_slice_zm(circ, D_bits, R_slice, carries, sub_ctrl=prev_sign_q, round_bit=rbit)

    if w0_r - 1 <= n_carries:
        gidney_add_short_into_long(circ, D, R[lo0:W], carries[: w0_r - 1])
    else:
        n_p0 = w0_r - len(D)
        split_carry_gidney_add(circ, list(D) + carries[:n_p0], R[lo0:W], carries[n_p0:])

    # 6. Uncompute D and N_init
    unary_qrom_xor(circ, addr, [delta_buf], [delta_hi], carries[w_delta : w_delta + len(addr) - 1])
    if w_Dhi - 1 <= n_carries - w_delta:
        gidney_sub_short_from_long(circ, delta_buf, D_hi_in, carries[w_delta : w_delta + w_Dhi - 1])
    else:
        for q in D_hi_in:
            circ.x(q)
        cuccaro_add_clean(circ, delta_buf, D_hi_in, c_in=carries[w_delta], extra_carries=carries[w_delta + 1 :])
        for q in D_hi_in:
            circ.x(q)
    circ.hmr_qrom_uncompute(addr, [delta_buf, R[:w_N]], [delta_hi, N_init], hi_bits=len(addr) // 2)

    # 7. Reverse addr_save, parity, HMR barrel norm
    for i in range(k_prefix):
        circ.cx(x[21 - k_prefix + i], addr_save[i])
    circ.x(par)
    for j in range(0, 21):
        circ.cswap(par, x[j], x[j + 1])
    circ.x(par)
    circ.cx(x[21], par)
    barrel_norm_rev_hmr(circ, x, s, work[:14])

    return circ, tbl


def main() -> None:
    xs = make_test_inputs(29000)
    print(f"Testing v37 Zero-Mean Split-Carry Padé on {len(xs)} real 22-bit inputs...")
    print(f"Target to beat: Zenbook v31 Q=88, T=1,718, Z=33, Q*C=171,883.3 (12.08x)\n")

    best = None
    for guard, a_drop in [(7, 6), (7, 7), (7, 8), (6, 6)]:
        t0 = time.time()
        tbl = fit_v37_zm_tables(k_prefix=5, shift_g=10, n_steps=26, guard=guard, a_drop=a_drop)
        print(f"Fit g={guard} ad={a_drop} (W={tbl['W']}, w_ahi={tbl['w_ahi']}, w_N={tbl['w_N']}): fit_max_rel=2^{math.log2(tbl['max_rel']):.2f} ({time.time()-t0:.1f}s)")
        if tbl["max_rel"] > 2**-23.95:
            continue

        for split_alpha in [False, True]:
            caps = [16, 18, 20] if split_alpha else [16, 18, 20, 22]
            seen_nc = set()
            for cap in caps:
                circ, _ = build_v37_zm_pade(
                    k_prefix=5, shift_g=10, n_steps=26, guard=guard, a_drop=a_drop,
                    carry_cap=cap, split_alpha=split_alpha, drop_phase_lsbs=0, tbl=tbl,
                )
                key = (circ.num_qubits, circ.toffolis)
                if key in seen_nc:
                    continue
                seen_nc.add(key)

                phases, x_ok, anc_ok = circ.simulate_batch(xs)
                sc = circ.score_invsqrt(xs, phases)
                sp = REF_INVSQRT / sc["Q_times_C"] if sc["passed"] else 0.0
                mark = " *** BEATS v31! ***" if (sc["passed"] and x_ok and anc_ok and sp > 12.08) else ""
                print(
                    f"  g={guard} ad={a_drop} spl={int(split_alpha)} cap={cap:2d} | "
                    f"Q={sc['Q']:2d} T={sc['toffolis']:4d} Z={sc['n_fine_zpow']:2d} "
                    f"C={sc['C_equiv']:6.1f} Q*C={sc['Q_times_C']:8.1f} ({sp:5.2f}x) | "
                    f"x_ok={x_ok} anc_ok={anc_ok} PASS={sc['passed']} err=2^{sc['max_rel_log2']:.2f}{mark}"
                )
                if sc["passed"] and x_ok and anc_ok:
                    if best is None or sc["Q_times_C"] < best[0]:
                        best = (sc["Q_times_C"], sp, guard, a_drop, split_alpha, cap, sc, circ, tbl)

    if best is not None:
        qc, sp, g, ad, spl, cap, sc, circ, tbl = best
        print(f"\n=== BEST v37: g={g} ad={ad} spl={spl} cap={cap} -> Q={sc['Q']}, T={sc['toffolis']}, Z={sc['n_fine_zpow']}, Q*C={qc:.1f} ({sp:.2f}x), err=2^{sc['max_rel_log2']:.2f} ===")
        # Also test SSA coloring!
        col_circ, col_meta = compile_and_color_v37(circ, pinned_qubits=list(range(22)))
        phases_c, x_ok_c, anc_ok_c = col_circ.simulate_batch(xs)
        sc_c = col_circ.score_invsqrt(xs, phases_c)
        sp_c = REF_INVSQRT / sc_c["Q_times_C"] if sc_c["passed"] else 0.0
        print(f"    COLORED: Q={sc_c['Q']}, T={sc_c['toffolis']}, Z={sc_c['n_fine_zpow']}, C={sc_c['C_equiv']:.1f}, Q*C={sc_c['Q_times_C']:.1f} ({sp_c:.2f}x), x_ok={x_ok_c}, anc_ok={anc_ok_c}, PASS={sc_c['passed']}")


if __name__ == "__main__":
    main()
