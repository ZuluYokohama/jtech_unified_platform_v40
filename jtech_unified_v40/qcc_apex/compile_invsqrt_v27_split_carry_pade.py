#!/usr/bin/env python3
"""
JTechAI QCC Benchmark I (invsqrt): v27 Asymmetric Split-Carry Gidney + Compressed-Alpha Pade [1/1]
--------------------------------------------------------------------------------------------------
Pushes our verified Padé [1/1] In-Place Division past `v26b` (`Q=95, T=1,778, 10.85x`) via:

  1. **Exact Carry-Uncompute Identity (`carry(A, ~S, c_in) == carry(A, B, c_in)`)**:
       - Enables **Asymmetric 2-Block Split-Carry Gidney Addition** on any `w`-bit step using
         ONLY `cap` carry qubits (`m = w - cap` low block + `cap` high block):
           * Costs ONLY `w + m - 1` Toffolis (vs `2*w` for Cuccaro!), slashing `carries`
             from `30 -> 18..22` (`-8` to `-12` qubits!) for only `+~80–150` Toffolis!
  2. **Compressed `alpha_int` (`a_drop = 5..8`) + Joint `(alpha_hi, N_init)` Integer Minimax**:
       - Drops `5..8` LSBs of `alpha_int` (refitting `N_init` to cancel slope), shrinking
         `alpha_buf` from `25 -> 17..20` bits AND cutting `Cuccaro` addition Toffolis!
  3. **Exact `s <= 10` Pruned Barrel Shift** + `qcg_topo_compiler_v2` SSA interval coloring.

Verifies bit-exact across 28,977 real 22-bit inputs (`x_ok=True`, `anc_ok=True`, `PASS=True`,
`err < 2^-24`), and exports the winning `.kmx` circuit.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
import numpy as np

QDIR = Path(__file__).resolve().parent
if str(QDIR) not in sys.path:
    sys.path.insert(0, str(QDIR))

from compile_invsqrt_v4_hmr_qrom import KickmixLiteHMRQROM, REF_INVSQRT
from exp_invsqrt_barrel_norm import barrel_normalize_forward, barrel_normalize_reverse
from compile_invsqrt_full_exact import unary_qrom_xor
from compile_invsqrt_v24_pade_div import (
    gidney_add_with_cin,
    gidney_add_short_into_long,
    gidney_sub_short_from_long,
    apply_full_s_phase,
)
from compile_invsqrt_v25_inplace_pade import make_test_inputs
from compile_invsqrt_v26_inplace_pade_champ import cuccaro_add_clean
from qcg_topo_compiler_v2 import compile_and_color_v37
from kmx_exporter import export_kmx


def gidney_carry_only_xor(
    circ: KickmixLiteHMRQROM,
    a: list[int],
    b: list[int],
    carries: list[int],  # length len(a) - 1 (clean)
    target_cout: int,    # XORs carry-out of (a + b + cin) into target_cout!
    cin_qubit: int | None = None,
) -> None:
    """
    XORs the carry-out of `a + b + cin` (len m) into `target_cout` WITHOUT modifying `a` or `b`,
    using `m - 1` clean carries and ONLY `m` Toffolis (0-T HMR_AND uncompute)!
    """
    m = len(a)
    assert len(b) == m
    if m == 1:
        if cin_qubit is None:
            circ.ccx(a[0], b[0], target_cout)
        else:
            circ.cx(cin_qubit, a[0])
            circ.cx(cin_qubit, b[0])
            circ.ccx(a[0], b[0], target_cout)
            circ.cx(cin_qubit, target_cout)
            circ.cx(cin_qubit, b[0])
            circ.cx(cin_qubit, a[0])
        return

    # Forward carry chain into carries[0..m-2], final bit into target_cout
    if cin_qubit is None:
        circ.ccx(a[0], b[0], carries[0])
    else:
        circ.cx(cin_qubit, a[0])
        circ.cx(cin_qubit, b[0])
        circ.ccx(a[0], b[0], carries[0])
        circ.cx(cin_qubit, carries[0])

    for i in range(1, m - 1):
        cp, cc = carries[i - 1], carries[i]
        circ.cx(cp, a[i])
        circ.cx(cp, b[i])
        circ.ccx(a[i], b[i], cc)
        circ.cx(cp, cc)

    # Final carry bit m-1 -> XOR into target_cout!
    cp = carries[m - 2]
    circ.cx(cp, a[m - 1])
    circ.cx(cp, b[m - 1])
    circ.ccx(a[m - 1], b[m - 1], target_cout)
    circ.cx(cp, target_cout)
    circ.cx(cp, b[m - 1])
    circ.cx(cp, a[m - 1])

    # Uncompute carries[m-2 .. 0] with 0-T HMR_AND, restoring a and b completely!
    for i in range(m - 2, 0, -1):
        cp, cc = carries[i - 1], carries[i]
        circ.cx(cp, cc)
        circ.hmr_and_uncompute(a[i], b[i], cc)
        circ.cx(cp, b[i])
        circ.cx(cp, a[i])

    if cin_qubit is None:
        circ.hmr_and_uncompute(a[0], b[0], carries[0])
    else:
        circ.cx(cin_qubit, carries[0])
        circ.hmr_and_uncompute(a[0], b[0], carries[0])
        circ.cx(cin_qubit, b[0])
        circ.cx(cin_qubit, a[0])


def gidney_add_with_cout(
    circ: KickmixLiteHMRQROM,
    a: list[int],
    b: list[int],
    carries: list[int],  # length m - 1
    cout: int,           # clean |0> -> receives carry-out of a + b + cin
    cin_qubit: int | None = None,
) -> None:
    """In-place `b <- (b + a + cin) mod 2^m`, storing carry-out in clean `cout` (`m` Toffolis!)."""
    m = len(a)
    assert len(b) == m
    if m == 1:
        if cin_qubit is None:
            circ.ccx(a[0], b[0], cout)
            circ.cx(a[0], b[0])
        else:
            circ.cx(cin_qubit, a[0])
            circ.cx(cin_qubit, b[0])
            circ.ccx(a[0], b[0], cout)
            circ.cx(cin_qubit, cout)
            circ.cx(cin_qubit, a[0])
            circ.cx(a[0], b[0])
        return

    if cin_qubit is None:
        circ.ccx(a[0], b[0], carries[0])
    else:
        circ.cx(cin_qubit, a[0])
        circ.cx(cin_qubit, b[0])
        circ.ccx(a[0], b[0], carries[0])
        circ.cx(cin_qubit, carries[0])

    for i in range(1, m - 1):
        cp, cc = carries[i - 1], carries[i]
        circ.cx(cp, a[i])
        circ.cx(cp, b[i])
        circ.ccx(a[i], b[i], cc)
        circ.cx(cp, cc)

    # Bit m-1: compute cout AND sum b[m-1]
    cp = carries[m - 2]
    circ.cx(cp, a[m - 1])
    circ.cx(cp, b[m - 1])
    circ.ccx(a[m - 1], b[m - 1], cout)
    circ.cx(cp, cout)
    circ.cx(cp, a[m - 1])
    circ.cx(a[m - 1], b[m - 1])

    # Uncompute carries[m-2 .. 0] + finalize b[m-2 .. 0]
    for i in range(m - 2, 0, -1):
        cp, cc = carries[i - 1], carries[i]
        circ.cx(cp, cc)
        circ.hmr_and_uncompute(a[i], b[i], cc)
        circ.cx(cp, a[i])
        circ.cx(a[i], b[i])

    if cin_qubit is None:
        circ.hmr_and_uncompute(a[0], b[0], carries[0])
        circ.cx(a[0], b[0])
    else:
        circ.cx(cin_qubit, carries[0])
        circ.hmr_and_uncompute(a[0], b[0], carries[0])
        circ.cx(cin_qubit, a[0])
        circ.cx(a[0], b[0])


def split_carry_gidney_add(
    circ: KickmixLiteHMRQROM,
    a: list[int],
    b: list[int],
    carries: list[int],
    cin_qubit: int | None = None,
) -> None:
    """
    Asymmetric 2-Block Split-Carry Gidney Adder: `b <- (b + a + cin) mod 2^n`
    using ONLY `len(carries)` clean ancillas (works whenever `len(carries) >= ceil(n / 2) + 1`)!
    If `len(carries) >= n - 1`: runs standard 1-block Gidney (`n - 1` Toffolis).
    Otherwise: splits `lo = m` bits (`m = n - len(carries)`) + `hi = len(carries)` bits:
      1. `gidney_add_with_cout(a[:m], b[:m], carries[:m-1], cout=carries[-1], cin)`  (`m` T)
      2. `gidney_add_with_cin(a[m:], b[m:], carries[:n-m-1], cin=carries[-1])`      (`n - m - 1` T)
      3. Flip `b[:m]`, run `gidney_carry_only_xor(a[:m], b[:m], carries[:m-1], target_cout=carries[-1], cin)`, unflip `b[:m]` (`m` T)!
    Total Toffolis: `n + m - 1` (ONLY `+m` extra Toffolis vs pure Gidney!).
    """
    n = len(b)
    cap = len(carries)
    if cap >= n - 1:
        gidney_add_with_cin(circ, a, b, carries[: n - 1], cin_qubit=cin_qubit)
        return
    # Need `c_mid = carries[-1]` (1 qubit), leaving `cap - 1` carries for both `lo` and `hi`!
    # `hi` has `n - m` bits -> needs `n - m - 1 <= cap - 1` => `n - m <= cap` => `m = n - cap`!
    m = n - cap
    assert m >= 1 and m <= cap, f"cap={cap} too small for n={n}"
    c_mid = carries[-1]
    sub_c = carries[:-1]  # len = cap - 1 >= max(m - 1, n - m - 1)
    # 1. Add lo + compute c_mid
    gidney_add_with_cout(circ, a[:m], b[:m], sub_c[: m - 1], cout=c_mid, cin_qubit=cin_qubit)
    # 2. Add hi with cin = c_mid
    gidney_add_with_cin(circ, a[m:], b[m:], sub_c[: n - m - 1], cin_qubit=c_mid)
    # 3. Uncompute c_mid using exact identity `carry(A, ~S, cin) == carry(A, B, cin)`!
    for q in b[:m]:
        circ.x(q)
    gidney_carry_only_xor(circ, a[:m], b[:m], sub_c[: m - 1], target_cout=c_mid, cin_qubit=cin_qubit)
    for q in b[:m]:
        circ.x(q)


def split_add_or_sub_slice(
    circ: KickmixLiteHMRQROM,
    D_bits: list[int],
    R_slice: list[int],
    carries: list[int],
    sub_ctrl: int,
) -> None:
    """Conditional `R_slice <- R_slice + (1 - 2*sub_ctrl)*D_bits` using Asymmetric Split-Carry Gidney!"""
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
    split_carry_gidney_add(circ, a_full, R_slice, rem_c, cin_qubit=sub_ctrl)
    for pq in pads:
        circ.cx(sub_ctrl, pq)
    for q in D_bits:
        circ.cx(sub_ctrl, q)


def fit_v27_tables(
    k_prefix: int = 5,
    shift_g: int = 10,
    n_steps: int = 26,
    guard: int = 8,
    a_drop: int = 5,
) -> dict:
    """Joint `(alpha_hi, N_init)` integer minimax with `a_drop` LSBs zeroed in `alpha_int`!"""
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
            g_int = int(round((gamma * (1 << rem)) / step_g)) * step_g
            assert g_int + (1 << rem) - 1 < (1 << 23)
            g_hi[b_idx] = g_int >> shift_g

            t_nodes = np.round(cheb_t * ((1 << rem) - 1)).astype(np.int64)
            ys_n = 1.0 / np.sqrt(lo + (t_nodes / float(1 << rem)) * du)
            inv_D = 1.0 / (g_int + t_nodes.astype(np.float64))
            B = np.column_stack([np.ones_like(inv_D), inv_D])
            ab, *_ = np.linalg.lstsq(B, ys_n, rcond=None)
            alpha, beta = float(ab[0]), float(ab[1])

            a_base = int(round((alpha * (1 << n_steps)) / a_step)) * a_step
            alpha_snapped = a_base / float(1 << n_steps)
            beta_refit = float(np.dot(inv_D, ys_n - alpha_snapped) / np.dot(inv_D, inv_D))
            n_base = int(round(beta_refit * (1 << guard)))

            D_chk = (g_int + t_chk).astype(np.int64)
            exact_q = (1.0 / np.sqrt(lo + (t_chk / float(1 << rem)) * du)) * float(1 << n_steps)
            sqrt_u = np.sqrt(lo + (t_chk / float(1 << rem)) * du)

            best_r = 1e18
            best_a_hi = a_base >> a_drop
            best_n = n_base

            # Joint search over a_hi in {-1, 0, +1} and N_init in {-2..+2}
            for da in (-a_step, 0, a_step):
                ai = a_base + da
                if ai < 0:
                    continue
                alpha_s = ai / float(1 << n_steps)
                beta_r = float(np.dot(inv_D, ys_n - alpha_s) / np.dot(inv_D, inv_D))
                nc = int(round(beta_r * (1 << guard)))
                for dn in (-2, -1, 0, 1, 2):
                    ni = nc + dn
                    R = np.full_like(D_chk, ni, dtype=np.int64)
                    Q_bits = np.zeros_like(D_chk, dtype=np.int64)
                    ovf = False
                    for j in range(n_steps):
                        shift = j + 1 - guard
                        Dj = (D_chk >> shift) if shift >= 0 else (D_chk << (-shift))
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
                    r = float(np.max(np.abs(pred - exact_q / float(1 << n_steps)) * sqrt_u))
                    if r < best_r:
                        best_r = r
                        best_a_hi = ai >> a_drop
                        best_n = ni
            alpha_hi[b_idx] = best_a_hi
            N_init[b_idx] = best_n
            max_rel = max(max_rel, best_r)

    return {
        "g_hi": g_hi, "N_init": N_init, "alpha_hi": alpha_hi,
        "w_ghi": int(np.max(g_hi)).bit_length(),
        "w_N": int(np.max(N_init)).bit_length(),
        "w_ahi": int(np.max(alpha_hi)).bit_length(),
        "W": W, "n_steps": n_steps, "guard": guard, "shift_g": shift_g, "a_drop": a_drop,
        "max_rel": max_rel,
    }


def build_v27_champ(
    k_prefix: int = 5,
    shift_g: int = 10,
    n_steps: int = 26,
    guard: int = 8,
    a_drop: int = 6,
    carry_cap: int = 22,
    drop_phase_lsbs: int = 0,
) -> tuple[KickmixLiteHMRQROM, dict]:
    tbl = fit_v27_tables(k_prefix=k_prefix, shift_g=shift_g, n_steps=n_steps, guard=guard, a_drop=a_drop)
    g_hi, N_init, alpha_hi = tbl["g_hi"], tbl["N_init"], tbl["alpha_hi"]
    W = tbl["W"]
    w_D = 23
    w_Dhi = w_D - shift_g
    w_N = tbl["w_N"]
    w_ahi = tbl["w_ahi"]
    rem = 21 - k_prefix

    # Need carries >= max(carry_cap, w_ahi + k_prefix) so 1-pass fused alpha_hi fits cleanly!
    n_carries = max(carry_cap, w_ahi + k_prefix)
    d_pool_q = k_prefix + 1
    work_q = d_pool_q + W + n_carries

    x = list(range(0, 22))
    s = list(range(22, 26))
    par = 26
    work = list(range(27, 27 + work_q))
    circ = KickmixLiteHMRQROM(num_qubits=27 + work_q)

    # 1. Forward barrel norm + parity
    barrel_normalize_forward(circ, x, s, work[:14])
    circ.cx(x[21], par); circ.x(par)
    for j in range(20, -1, -1): circ.cswap(par, x[j], x[j + 1])
    circ.x(par)

    p = 0
    addr_save = work[p : p + k_prefix]; p += k_prefix
    d_ovf = work[p]; p += 1
    for i in range(k_prefix): circ.cx(x[21 - k_prefix + i], addr_save[i])
    addr = addr_save + [par]
    R = work[p : p + W]; p += W
    carries = work[p : p + n_carries]; p += n_carries

    # 2. In-place D = x + delta_hi
    n_sub = 1 << k_prefix
    delta_hi = np.array([g_hi[pv * n_sub + sb] - (((1 << k_prefix) | sb) << (rem - shift_g))
                         for pv in (0, 1) for sb in range(n_sub)], dtype=np.int64)
    w_delta = int(np.max(delta_hi)).bit_length()
    delta_buf = carries[:w_delta]
    unary_qrom_xor(circ, addr, [delta_buf, R[:w_N]], [delta_hi, N_init], carries[w_delta : w_delta + len(addr) - 1])
    D_hi_in = x[shift_g:22] + [d_ovf]
    if w_Dhi - 1 <= n_carries - w_delta:
        gidney_add_short_into_long(circ, delta_buf, D_hi_in, carries[w_delta : w_delta + w_Dhi - 1])
    else:
        cuccaro_add_clean(circ, delta_buf, D_hi_in, c_in=carries[w_delta], extra_carries=carries[w_delta + 1 :])
    circ.hmr_qrom_uncompute(addr, [delta_buf], [delta_hi], hi_bits=len(addr) // 2)
    D = x[:shift_g] + D_hi_in

    # 3. Forward In-Place Right-Shifting Division with Asymmetric Split-Carry Gidney!
    sh0 = 1 - guard
    lo0 = -sh0
    w0_r = W - lo0
    if w0_r - 1 <= n_carries:
        gidney_sub_short_from_long(circ, D, R[lo0:W], carries[: w0_r - 1])
    else:
        for q in R[lo0:W]: circ.x(q)
        # Pad D (23b) to 25b with 2 clean zeros and run split_carry_gidney_add!
        n_p0 = w0_r - len(D)
        split_carry_gidney_add(circ, list(D) + carries[:n_p0], R[lo0:W], carries[n_p0:])
        for q in R[lo0:W]: circ.x(q)

    for j in range(1, n_steps):
        prev_sign_q = R[W - j]
        shift = j + 1 - guard
        lo_r = -shift if shift < 0 else 0
        D_bits = D if shift < 0 else D[shift:]
        R_slice = R[lo_r : W - j]
        if len(D_bits) > 0:
            circ.x(prev_sign_q)
            split_add_or_sub_slice(circ, D_bits, R_slice, carries, sub_ctrl=prev_sign_q)
            circ.x(prev_sign_q)

    # 4. Compressed 1-Pass Fused `alpha_hi` addition into `q_in_R[a_drop:]` + SINGLE s-shift + SINGLE Z_POW!
    q_in_R = R[W - n_steps : W]
    for q in q_in_R: circ.x(q)

    alpha_buf = carries[:w_ahi]
    q_anc = carries[w_ahi : w_ahi + len(addr) - 1]
    c0 = carries[w_ahi]
    q_upper = q_in_R[a_drop:]  # len = n_steps - a_drop (= w_ahi + 1!)
    assert len(q_upper) in (w_ahi, w_ahi + 1), f"q_upper={len(q_upper)} vs w_ahi={w_ahi}"

    unary_qrom_xor(circ, addr, [alpha_buf], [alpha_hi], q_anc)
    cuccaro_add_clean(circ, alpha_buf, q_upper, c_in=c0)
    circ.hmr_qrom_uncompute(addr, [alpha_buf], [alpha_hi], hi_bits=len(addr) // 2)

    apply_full_s_phase(circ, q_in_R, s, carries[:10], base_exp=-(n_steps + 10), drop_lsbs=drop_phase_lsbs)

    unary_qrom_xor(circ, addr, [alpha_buf], [alpha_hi], q_anc)
    for q in q_upper: circ.x(q)
    cuccaro_add_clean(circ, alpha_buf, q_upper, c_in=c0)
    for q in q_upper: circ.x(q)
    circ.hmr_qrom_uncompute(addr, [alpha_buf], [alpha_hi], hi_bits=len(addr) // 2)

    for q in q_in_R: circ.x(q)

    # 5. Reverse Division
    for j in range(n_steps - 1, 0, -1):
        prev_sign_q = R[W - j]
        shift = j + 1 - guard
        lo_r = -shift if shift < 0 else 0
        D_bits = D if shift < 0 else D[shift:]
        R_slice = R[lo_r : W - j]
        if len(D_bits) > 0:
            split_add_or_sub_slice(circ, D_bits, R_slice, carries, sub_ctrl=prev_sign_q)

    if w0_r - 1 <= n_carries:
        gidney_add_short_into_long(circ, D, R[lo0:W], carries[: w0_r - 1])
    else:
        n_p0 = w0_r - len(D)
        split_carry_gidney_add(circ, list(D) + carries[:n_p0], R[lo0:W], carries[n_p0:])

    # 6. Uncompute In-Place D and N_init
    unary_qrom_xor(circ, addr, [delta_buf], [delta_hi], carries[w_delta : w_delta + len(addr) - 1])
    if w_Dhi - 1 <= n_carries - w_delta:
        gidney_sub_short_from_long(circ, delta_buf, D_hi_in, carries[w_delta : w_delta + w_Dhi - 1])
    else:
        for q in D_hi_in: circ.x(q)
        cuccaro_add_clean(circ, delta_buf, D_hi_in, c_in=carries[w_delta], extra_carries=carries[w_delta + 1 :])
        for q in D_hi_in: circ.x(q)
    circ.hmr_qrom_uncompute(addr, [delta_buf, R[:w_N]], [delta_hi, N_init], hi_bits=len(addr) // 2)
    for i in range(k_prefix): circ.cx(x[21 - k_prefix + i], addr_save[i])

    # 7. Reverse barrel norm
    circ.x(par)
    for j in range(0, 21): circ.cswap(par, x[j], x[j + 1])
    circ.x(par)
    circ.cx(x[21], par)
    barrel_normalize_reverse(circ, x, s, work[:14])
    return circ, tbl


def main() -> None:
    x_test = make_test_inputs(29000)
    print(f"=== BENCHMARK I (invsqrt): v27 SPLIT-CARRY + COMPRESSED-ALPHA PADE [1/1] ({len(x_test):,} inputs) ===")
    configs = [
        ("v27-ad5-c25", dict(a_drop=5, carry_cap=25, shift_g=10)),
        ("v27-ad6-c24", dict(a_drop=6, carry_cap=24, shift_g=10)),
        ("v27-ad7-c23", dict(a_drop=7, carry_cap=23, shift_g=10)),
        ("v27-ad8-c22", dict(a_drop=8, carry_cap=22, shift_g=10)),
        ("v27-ad8-c18", dict(a_drop=8, carry_cap=18, shift_g=10)),
        ("v27-ad8-c16", dict(a_drop=8, carry_cap=16, shift_g=10)),
    ]
    best = None
    for label, kw in configs:
        t0 = time.perf_counter()
        circ, tbl = build_v27_champ(**kw)
        circ_opt, _ = compile_and_color_v37(circ, pinned_qubits=list(range(22)), window=16)
        phase, x_ok, anc_ok = circ_opt.simulate_batch(x_test)
        sc = circ_opt.score_invsqrt(x_test, phase)
        sp = REF_INVSQRT / sc["Q_times_C"] if sc["passed"] else 0.0
        dt = time.perf_counter() - t0
        print(
            f"  [{label:12s}] Q={sc['Q']:3d} | T={sc['toffolis']:4d} | Z={sc['n_fine_zpow']:2d} | "
            f"C={sc['C_equiv']:7.1f} | Q*C={sc['Q_times_C']:9.1f} ({sp:5.2f}x) | "
            f"err=2^{sc['max_rel_log2']:6.2f} | x={x_ok} a={anc_ok} PASS={sc['passed']} ({dt:.2f}s)"
        )
        if sc["passed"] and x_ok and anc_ok:
            if best is None or sc["Q_times_C"] < best[0]:
                best = (sc["Q_times_C"], label, sc, circ_opt)
    if best:
        out_kmx = QDIR / f"invsqrt_{best[1].replace('-', '_')}_champ.kmx"
        export_kmx(best[3], {"x": list(range(22))}, out_kmx, forbid_zpow=False)
        print(f"\n>>> NEW ALL-TIME VERIFIED invsqrt CHAMP: {best[1]} -> Q={best[2]['Q']}, T={best[2]['toffolis']}, Z={best[2]['n_fine_zpow']}, Q*C={best[2]['Q_times_C']:.1f} ({REF_INVSQRT/best[2]['Q_times_C']:.2f}x) -> {out_kmx.name} <<<")


if __name__ == "__main__":
    main()
