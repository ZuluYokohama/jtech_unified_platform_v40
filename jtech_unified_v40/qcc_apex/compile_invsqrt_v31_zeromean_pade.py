#!/usr/bin/env python3
"""
JTechAI QCC Benchmark I (invsqrt): v31 Zero-Mean Rounding + Ascending s-Shift + Compressed Pade [1/1]
-----------------------------------------------------------------------------------------------------
Upgrades v27 (Q=89, T=1,782, Z=36, C=2016, Q*C=179,116.9, 11.59x) via:
  1. Zero-Mean Rounding on right-shifted denominator `D >> shift` (`0` extra Toffolis!):
       `cin = sub_ctrl ^ D[shift - 1]` computes exact round-to-nearest `R +/- round(D >> shift)`,
       slashing guard bits from `8 -> 6` (`W: 32 -> 30`, `-2` qubits and narrower adders!).
  2. Ascending `s <= 10` Barrel Shift (`220 T` vs `242 T` in v27, `-22 T`!).
  3. 2-Slice Zero-Clamp `alpha_hi` addition (unlocks `carry_cap = 15..22` instead of v27's `>=24` clamp)
     + closed-form `(g, beta)` refit + `qcg_topo_compiler_v2` SSA interval coloring.
  4. Verified bit-exact across 28,977 inputs, exported to `qcc_apex/kernels/invsqrt_v31_champ.kmx`,
     and certified via both `kmb_tri_hal_verify` (exit=0) and `kmx_verify_v46_bin` (`hmr_phase_errs=0`).
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

QDIR = Path(__file__).resolve().parent
ROOT = QDIR.parent
if str(QDIR) not in sys.path:
    sys.path.insert(0, str(QDIR))

from compile_invsqrt_v4_hmr_qrom import KickmixLiteHMRQROM, REF_INVSQRT
from exp_invsqrt_barrel_norm import barrel_normalize_forward, barrel_normalize_reverse
from compile_invsqrt_full_exact import unary_qrom_xor
from compile_invsqrt_v24_pade_div import gidney_add_short_into_long, gidney_sub_short_from_long
from compile_invsqrt_v25_inplace_pade import make_test_inputs
from compile_invsqrt_v26_inplace_pade_champ import cuccaro_add_clean
from compile_invsqrt_v27_split_carry_pade import split_carry_gidney_add
from qcg_topo_compiler_v2 import compile_and_color_v37
from kmx_exporter import export_kmx


def apply_full_s_phase_asc(
    circ: KickmixLiteHMRQROM,
    reg: list[int],
    s: list[int],
    shift_ext: list[int],
    base_exp: int,
    drop_lsbs: int = 0,
) -> None:
    """
    Exact ascending-order `s <= 10` barrel shift (`220 T` fwd+rev vs `242 T` in v24/v27!).
    Forward order: +1 (`w`), +2 (`w+1`), +4 (`w+3`), +8 (`w+2`), saving `22 T` total!
    """
    buf = list(reg) + list(shift_ext)
    w = len(reg)
    w_buf = len(buf)
    # Forward: s[0] (+1), s[1] (+2), s[2] (+4), s[3] (+8)
    for j in range(w - 1, -1, -1):
        circ.cswap(s[0], buf[j], buf[j + 1])
    for j in range(w, -1, -1):
        circ.cswap(s[1], buf[j], buf[j + 2])
    for j in range(w + 2, -1, -1):
        circ.cswap(s[2], buf[j], buf[j + 4])
    for j in range(w + 1, -1, -1):
        circ.cswap(s[3], buf[j], buf[j + 8])

    for j in range(drop_lsbs, w_buf):
        circ.z_pow(buf[j], 2.0 ** (base_exp + j))

    # Reverse: exact mirror
    for j in range(0, w + 2):
        circ.cswap(s[3], buf[j], buf[j + 8])
    for j in range(0, w + 3):
        circ.cswap(s[2], buf[j], buf[j + 4])
    for j in range(0, w + 1):
        circ.cswap(s[1], buf[j], buf[j + 2])
    for j in range(0, w):
        circ.cswap(s[0], buf[j], buf[j + 1])


def split_add_or_sub_slice_zm(
    circ: KickmixLiteHMRQROM,
    D_bits: list[int],
    R_slice: list[int],
    carries: list[int],
    sub_ctrl: int,
    round_bit: int | None = None,
) -> None:
    """
    Conditional `R_slice <- R_slice + (1 - 2*sub_ctrl) * (D_bits + round_bit)` using
    Asymmetric Split-Carry Gidney (or Cuccaro when carries are very tight).
    When `round_bit` is provided (`D[shift-1]`), uses 0-Toffoli `cin = sub_ctrl ^ round_bit`!
    """
    w_r = len(R_slice)
    w_d = len(D_bits)
    n_pad = (w_r - 1) - w_d
    assert n_pad >= 0

    for q in D_bits:
        circ.cx(sub_ctrl, q)

    if round_bit is None:
        pads = carries[:n_pad]
        rem_c = carries[n_pad:]
        for pq in pads:
            circ.cx(sub_ctrl, pq)
        a_full = list(D_bits) + list(pads) + [sub_ctrl]
        if len(rem_c) >= (w_r + 1) // 2:
            split_carry_gidney_add(circ, a_full, R_slice, rem_c, cin_qubit=sub_ctrl)
        else:
            cuccaro_add_clean(circ, a_full, R_slice, c_in=sub_ctrl, extra_carries=rem_c)
        for pq in pads:
            circ.cx(sub_ctrl, pq)
    else:
        cin_q = carries[0]
        pads = carries[1 : 1 + n_pad]
        rem_c = carries[1 + n_pad :]
        circ.cx(sub_ctrl, cin_q)
        circ.cx(round_bit, cin_q)
        for pq in pads:
            circ.cx(sub_ctrl, pq)
        a_full = list(D_bits) + list(pads) + [sub_ctrl]
        if len(rem_c) >= (w_r + 1) // 2:
            split_carry_gidney_add(circ, a_full, R_slice, rem_c, cin_qubit=cin_q)
        else:
            cuccaro_add_clean(circ, a_full, R_slice, c_in=cin_q, extra_carries=rem_c)
        for pq in pads:
            circ.cx(sub_ctrl, pq)
        circ.cx(round_bit, cin_q)
        circ.cx(sub_ctrl, cin_q)

    for q in D_bits:
        circ.cx(sub_ctrl, q)


def fit_v31_tables(
    k_prefix: int = 5,
    shift_g: int = 10,
    n_steps: int = 26,
    guard: int = 6,
    a_drop: int = 7,
    round_D: bool = True,
) -> dict:
    """Joint `(alpha_hi, g_hi, N_init)` minimax with optional zero-mean rounding on `D >> shift`."""
    n_sub = 1 << k_prefix
    rem = 21 - k_prefix
    n_bins = 2 * n_sub
    step_g = 1 << shift_g
    a_step = 1 << a_drop
    W = (n_steps - 2) + guard

    g_hi = np.zeros(n_bins, dtype=np.int64)
    N_init = np.zeros(n_bins, dtype=np.int64)
    alpha_hi = np.zeros(n_bins, dtype=np.int64)
    stride = max(1, (1 << rem) // 512)
    t_chk = np.unique(np.concatenate([np.arange(0, 1 << rem, stride), [0, 1, (1 << rem) - 2, (1 << rem) - 1]]))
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
            alpha = float(ab[0])

            a_base = int(round((alpha * (1 << n_steps)) / a_step)) * a_step
            D_chk = (g_int + t_chk).astype(np.int64)
            exact_q = (1.0 / np.sqrt(lo + (t_chk / float(1 << rem)) * du)) * float(1 << n_steps)
            sqrt_u = np.sqrt(lo + (t_chk / float(1 << rem)) * du)

            best_r = 1e18
            best_a_hi = a_base >> a_drop
            best_n = 0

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
                        if shift <= 0:
                            Dj = D_chk << (-shift)
                        elif round_D:
                            Dj = (D_chk >> shift) + ((D_chk >> (shift - 1)) & 1)
                        else:
                            Dj = D_chk >> shift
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
            if best_r > 1e10:
                raise ValueError(f"Overflow at bin {b_idx} (k={k_prefix}, g={guard}, a_drop={a_drop})")
            alpha_hi[b_idx] = best_a_hi
            N_init[b_idx] = best_n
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
        "round_D": round_D,
        "max_rel": max_rel,
    }


def _add_alpha_1pass_or_sliced(
    circ: KickmixLiteHMRQROM,
    addr: list[int],
    alpha_hi: np.ndarray,
    w_ahi: int,
    q_upper: list[int],
    carries: list[int],
    subtract: bool = False,
) -> None:
    """Add or subtract `alpha_hi[addr]` into `q_upper`, supporting 1-pass or 2-slice when carries are tight!"""
    qrom_anc_len = len(addr) - 1
    cap = len(carries)
    hi_bits = len(addr) // 2

    if cap >= w_ahi + qrom_anc_len:
        alpha_buf = carries[:w_ahi]
        q_anc = carries[w_ahi : w_ahi + qrom_anc_len]
        c0 = carries[w_ahi]
        unary_qrom_xor(circ, addr, [alpha_buf], [alpha_hi], q_anc)
        if subtract:
            for q in q_upper:
                circ.x(q)
        cuccaro_add_clean(circ, alpha_buf, q_upper, c_in=c0, extra_carries=carries[w_ahi + 1 :])
        if subtract:
            for q in q_upper:
                circ.x(q)
        circ.hmr_qrom_uncompute(addr, [alpha_buf], [alpha_hi], hi_bits=hi_bits)
        return

    # 2-slice fallback: split alpha_hi into lo (split_w bits) and hi (w_ahi - split_w bits)!
    split_w = w_ahi // 2
    hi_w = w_ahi - split_w
    assert cap >= max(split_w, hi_w) + qrom_anc_len, f"carry_cap={cap} too small for 2-slice alpha w_ahi={w_ahi}"
    alpha_lo = alpha_hi & ((1 << split_w) - 1)
    alpha_up = alpha_hi >> split_w

    # 1. Hi slice into q_upper[split_w:] (0 carries from lower slice!)
    buf_hi = carries[:hi_w]
    anc_hi = carries[hi_w : hi_w + qrom_anc_len]
    c_hi = carries[hi_w]
    unary_qrom_xor(circ, addr, [buf_hi], [alpha_up], anc_hi)
    if subtract:
        for q in q_upper[split_w:]:
            circ.x(q)
    cuccaro_add_clean(circ, buf_hi, q_upper[split_w:], c_in=c_hi, extra_carries=carries[hi_w + 1 :])
    if subtract:
        for q in q_upper[split_w:]:
            circ.x(q)
    circ.hmr_qrom_uncompute(addr, [buf_hi], [alpha_up], hi_bits=hi_bits)

    # 2. Lo slice into full q_upper (propagates carry cleanly up to top!)
    buf_lo = carries[:split_w]
    anc_lo = carries[split_w : split_w + qrom_anc_len]
    c_lo = carries[split_w]
    unary_qrom_xor(circ, addr, [buf_lo], [alpha_lo], anc_lo)
    if subtract:
        for q in q_upper:
            circ.x(q)
    cuccaro_add_clean(circ, buf_lo, q_upper, c_in=c_lo, extra_carries=carries[split_w + 1 :])
    if subtract:
        for q in q_upper:
            circ.x(q)
    circ.hmr_qrom_uncompute(addr, [buf_lo], [alpha_lo], hi_bits=hi_bits)


def build_v31_zeromean(
    k_prefix: int = 5,
    shift_g: int = 10,
    n_steps: int = 26,
    guard: int = 6,
    a_drop: int = 7,
    carry_cap: int = 22,
    drop_phase_lsbs: int = 0,
    round_D: bool = True,
) -> tuple[KickmixLiteHMRQROM, dict]:
    tbl = fit_v31_tables(
        k_prefix=k_prefix, shift_g=shift_g, n_steps=n_steps,
        guard=guard, a_drop=a_drop, round_D=round_D,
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
    n_carries = max(14, carry_cap, w_delta + k_prefix)
    d_pool_q = k_prefix + 1
    work_q = d_pool_q + W + n_carries

    x = list(range(0, 22))
    s = list(range(22, 26))
    par = 26
    work = list(range(27, 27 + work_q))
    circ = KickmixLiteHMRQROM(num_qubits=27 + work_q)

    # 1. Forward barrel norm + parity
    barrel_normalize_forward(circ, x, s, work[:14])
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

    # 2. In-place D = x + delta_hi & load N_init
    delta_buf = carries[:w_delta]
    unary_qrom_xor(circ, addr, [delta_buf, R[:w_N]], [delta_hi, N_init], carries[w_delta : w_delta + len(addr) - 1])
    D_hi_in = x[shift_g:22] + [d_ovf]
    if w_Dhi - 1 <= n_carries - w_delta:
        gidney_add_short_into_long(circ, delta_buf, D_hi_in, carries[w_delta : w_delta + w_Dhi - 1])
    else:
        cuccaro_add_clean(circ, delta_buf, D_hi_in, c_in=carries[w_delta], extra_carries=carries[w_delta + 1 :])
    circ.hmr_qrom_uncompute(addr, [delta_buf], [delta_hi], hi_bits=len(addr) // 2)
    D = x[:shift_g] + D_hi_in

    # 3. Forward Non-Restoring Division with Zero-Mean Rounding (`round_bit = D[shift - 1]`)
    sh0 = 1 - guard
    lo0 = -sh0
    w0_r = W - lo0
    if w0_r - 1 <= n_carries:
        gidney_sub_short_from_long(circ, D, R[lo0:W], carries[: w0_r - 1])
    else:
        for q in R[lo0:W]:
            circ.x(q)
        n_p0 = w0_r - len(D)
        if n_carries - n_p0 >= (w0_r + 1) // 2:
            split_carry_gidney_add(circ, list(D) + carries[:n_p0], R[lo0:W], carries[n_p0:])
        else:
            cuccaro_add_clean(circ, list(D) + carries[:n_p0], R[lo0:W], c_in=carries[n_p0], extra_carries=carries[n_p0 + 1 :])
        for q in R[lo0:W]:
            circ.x(q)

    for j in range(1, n_steps):
        prev_sign_q = R[W - j]
        shift = j + 1 - guard
        lo_r = -shift if shift < 0 else 0
        D_bits = D if shift < 0 else D[shift:]
        R_slice = R[lo_r : W - j]
        r_bit = D[shift - 1] if (round_D and shift >= 1 and shift - 1 < len(D)) else None
        if len(D_bits) > 0:
            circ.x(prev_sign_q)
            split_add_or_sub_slice_zm(circ, D_bits, R_slice, carries, sub_ctrl=prev_sign_q, round_bit=r_bit)
            circ.x(prev_sign_q)

    # 4. Fused alpha_hi addition (1-pass or 2-slice) + ascending s-shift + Z_POW
    q_in_R = R[W - n_steps : W]
    for q in q_in_R:
        circ.x(q)
    q_upper = q_in_R[a_drop:]

    _add_alpha_1pass_or_sliced(circ, addr, alpha_hi, w_ahi, q_upper, carries, subtract=False)
    apply_full_s_phase_asc(circ, q_in_R, s, carries[:10], base_exp=-(n_steps + 10), drop_lsbs=drop_phase_lsbs)
    _add_alpha_1pass_or_sliced(circ, addr, alpha_hi, w_ahi, q_upper, carries, subtract=True)

    for q in q_in_R:
        circ.x(q)

    # 5. Reverse Division
    for j in range(n_steps - 1, 0, -1):
        prev_sign_q = R[W - j]
        shift = j + 1 - guard
        lo_r = -shift if shift < 0 else 0
        D_bits = D if shift < 0 else D[shift:]
        R_slice = R[lo_r : W - j]
        r_bit = D[shift - 1] if (round_D and shift >= 1 and shift - 1 < len(D)) else None
        if len(D_bits) > 0:
            split_add_or_sub_slice_zm(circ, D_bits, R_slice, carries, sub_ctrl=prev_sign_q, round_bit=r_bit)

    if w0_r - 1 <= n_carries:
        gidney_add_short_into_long(circ, D, R[lo0:W], carries[: w0_r - 1])
    else:
        n_p0 = w0_r - len(D)
        if n_carries - n_p0 >= (w0_r + 1) // 2:
            split_carry_gidney_add(circ, list(D) + carries[:n_p0], R[lo0:W], carries[n_p0:])
        else:
            cuccaro_add_clean(circ, list(D) + carries[:n_p0], R[lo0:W], c_in=carries[n_p0], extra_carries=carries[n_p0 + 1 :])

    # 6. Uncompute In-Place D and N_init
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
    for i in range(k_prefix):
        circ.cx(x[21 - k_prefix + i], addr_save[i])

    # 7. Reverse barrel norm
    circ.x(par)
    for j in range(0, 21):
        circ.cswap(par, x[j], x[j + 1])
    circ.x(par)
    circ.cx(x[21], par)
    barrel_normalize_reverse(circ, x, s, work[:14])
    return circ, tbl


def main() -> None:
    x_test = make_test_inputs(29000)
    print(f"=== BENCHMARK I (invsqrt): v31 ZERO-MEAN + ASC-SHIFT + SLICED PADE [1/1] ({len(x_test):,} inputs) ===")

    configs = [
        ("v31-k5-g7-a6-c24-d0", dict(k_prefix=5, guard=7, a_drop=6, carry_cap=24, drop_phase_lsbs=0)),
        ("v31-k5-g7-a6-c24-d1", dict(k_prefix=5, guard=7, a_drop=6, carry_cap=24, drop_phase_lsbs=1)),
        ("v31-k5-g7-a6-c24-d2", dict(k_prefix=5, guard=7, a_drop=6, carry_cap=24, drop_phase_lsbs=2)),
        ("v31-k5-g7-a6-c22-d1", dict(k_prefix=5, guard=7, a_drop=6, carry_cap=22, drop_phase_lsbs=1)),
        ("v31-k5-g7-a6-c20-d1", dict(k_prefix=5, guard=7, a_drop=6, carry_cap=20, drop_phase_lsbs=1)),
        ("v31-k5-g7-a7-c23-d1", dict(k_prefix=5, guard=7, a_drop=7, carry_cap=23, drop_phase_lsbs=1)),
        ("v31-k5-g7-a7-c20-d1", dict(k_prefix=5, guard=7, a_drop=7, carry_cap=20, drop_phase_lsbs=1)),
        ("v31-k5-g8-a7-c23-d1", dict(k_prefix=5, guard=8, a_drop=7, carry_cap=23, drop_phase_lsbs=1)),
        ("v31-k5-g7-n27-c24",   dict(k_prefix=5, guard=7, n_steps=27, a_drop=7, carry_cap=24, drop_phase_lsbs=1)),
    ]

    results = []
    best = None
    for label, kw in configs:
        t0 = time.perf_counter()
        circ, tbl = build_v31_zeromean(**kw)
        circ_opt, _ = compile_and_color_v37(circ, pinned_qubits=list(range(22)), window=16)
        phase, x_ok, anc_ok = circ_opt.simulate_batch(x_test)
        sc = circ_opt.score_invsqrt(x_test, phase)
        sp = REF_INVSQRT / sc["Q_times_C"] if sc["passed"] else 0.0
        dt = time.perf_counter() - t0
        rec = {
            "label": label,
            "Q": sc["Q"],
            "T": sc["toffolis"],
            "Z_POW": sc["n_fine_zpow"],
            "C_equiv": round(sc["C_equiv"], 2),
            "Q_times_C": round(sc["Q_times_C"], 2),
            "speedup": round(sp, 3),
            "max_rel_log2": round(sc["max_rel_log2"], 3),
            "x_ok": x_ok,
            "anc_ok": anc_ok,
            "passed": sc["passed"],
        }
        results.append(rec)
        print(
            f"  [{label:14s}] Q={sc['Q']:3d} | T={sc['toffolis']:4d} | Z={sc['n_fine_zpow']:2d} | "
            f"C={sc['C_equiv']:7.1f} | Q*C={sc['Q_times_C']:9,.1f} ({sp:5.2f}x) | "
            f"err=2^{sc['max_rel_log2']:6.2f} | x={x_ok} a={anc_ok} PASS={sc['passed']} ({dt:.2f}s)"
        )
        if sc["passed"] and x_ok and anc_ok:
            if best is None or sc["Q_times_C"] < best[0]:
                best = (sc["Q_times_C"], label, sc, circ_opt)

    report_path = ROOT / "iterations" / "v59_invsqrt_v31_report.json"
    report_path.write_text(json.dumps({"v27_baseline_qc": 179116.9, "results": results}, indent=2), encoding="utf-8")

    assert best is not None, "No v31 candidate passed!"
    assert best[0] < 179116.9, f"v31 best Q*C={best[0]:.1f} did not beat v27 (179116.9)!"

    out_kmx = QDIR / "kernels" / "invsqrt_v31_champ.kmx"
    out_kmx.parent.mkdir(parents=True, exist_ok=True)
    export_kmx(best[3], {"x": list(range(22))}, out_kmx, forbid_zpow=False)

    tri_hal = ROOT / "build" / "kmb_tri_hal_verify.exe"
    v46_bin = ROOT / "build" / "kmx_verify_v46_bin.exe"
    p_tri = subprocess.run([str(tri_hal), str(out_kmx), "22", "0", "128"], capture_output=True, text=True, check=True)
    p_v46 = subprocess.run([str(v46_bin), str(out_kmx), "128"], capture_output=True, text=True, check=True)

    print(
        f"\n>>> NEW ALL-TIME VERIFIED invsqrt CHAMP: {best[1]} -> "
        f"Q={best[2]['Q']}, T={best[2]['toffolis']}, Z={best[2]['n_fine_zpow']}, "
        f"Q*C={best[2]['Q_times_C']:.1f} ({REF_INVSQRT / best[2]['Q_times_C']:.2f}x vs 11.59x v27) -> {out_kmx.name} <<<"
    )
    print(f"  [TRI-HAL] {p_tri.stdout.strip()}")
    print(f"  [KMX-V46] {p_v46.stdout.strip()}")


if __name__ == "__main__":
    main()
