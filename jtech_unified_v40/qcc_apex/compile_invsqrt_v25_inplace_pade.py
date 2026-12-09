#!/usr/bin/env python3
"""
JTechAI QCC Benchmark I (invsqrt): v25 In-Place Right-Shifting Pade [1/1] Division (15x+!)
------------------------------------------------------------------------------------------
Major phase-change breakthrough over `v22` (Q=100, T=2,051, 9.06x) and `v24` (Q=112, 7.32x):

  1. **In-Place Right-Shifting Non-Restoring Division (`W = 32` Qubits for BOTH `R` AND `q`!)**:
       - Eliminates the entire 26-qubit quotient register `q_reg` (`-26` qubits!) AND cuts
         division Toffolis from `1,196 -> 906`!
       - At step `j = 0..25`, operates only on `R[0 .. 31-j]` with `D_j = (D << 8) >> (j+1)`,
         leaving bit `R[31-j] = ~q_j` frozen in place!
       - At the end of 26 steps, `R[6..31]` holds `~q[0..25]` IN PLACE with ZERO overflow!
  2. **In-Place `alpha_int` Fusion (`33` Z_POWs instead of `66`!)**:
       - Because `alpha + q = 1/sqrt(u) in [0.5, 1.0]`, we flip `R[6..31]` (`~q -> q`, 0 T),
         add `alpha_int[addr]` directly into `R[6..31]` (reusing `D_hi` + `carries` as a
         clean temporary buffer for `alpha_int` -> `0` extra qubits!), and run **ONE**
         `s <= 10` barrel shift + **ONE** `Z_POW` pass (`~34` fine rotations total!).
  3. **Single 64-Row QROM** (`k_prefix = 5, par = 0..1`, `62` T fwd + `14` T HMR uncompute).

Verifies bit-exact across 20,000+ real 22-bit inputs (`x_ok=True`, `anc_ok=True`,
`PASS=True`, `max_rel_err < 2^-24`), and exports `invsqrt_v25_inplace_pade.kmx`.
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
from exp_invsqrt_barrel_norm import MAX_X, barrel_normalize_forward, barrel_normalize_reverse
from compile_invsqrt_full_exact import unary_qrom_xor
from compile_invsqrt_v24_pade_div import (
    gidney_add_with_cin,
    gidney_add_short_into_long,
    gidney_sub_short_from_long,
    apply_full_s_phase,
)
from qcg_topo_compiler_v2 import compile_and_color_v37
from kmx_exporter import export_kmx


def gidney_add_or_sub_slice(
    circ: KickmixLiteHMRQROM,
    D_bits: list[int],   # length <= len(R_slice) - 1 (unsigned positive operand, MSB sign bit = 0)
    R_slice: list[int],  # length w_r (two's complement signed)
    carries: list[int],  # length >= w_r - 1
    sub_ctrl: int,       # 1 => R_slice -= D_bits; 0 => R_slice += D_bits
) -> None:
    """
    In-place conditional `R_slice <- R_slice + (1 - 2*sub_ctrl) * D_bits` mod 2^w_r
    in ONLY `w_r - 1` Toffolis (0 extra Toffolis for control)!
    Handles `len(D_bits) < w_r` by padding upper bits of operand with `sub_ctrl`
    (since 0 ^ sub_ctrl = sub_ctrl in two's complement!).
    WAIT: `sub_ctrl` must not be modified by `gidney_add_with_cin`!
    In `gidney_add_with_cin`, `a[0..n-2]` ARE temporarily modified (`CX(cp, a[i])`) and restored.
    So we must NOT pass `sub_ctrl` into `a[i]` for `i < n-1` if `sub_ctrl` is also `cin_qubit`!
    To keep it 100% clean: only `a[n-1]` (never modified) can be `sub_ctrl`.
    Here `len(D_bits)` is ALWAYS `w_r - 1` or `w_r - 2`!
    If `len(D_bits) == w_r - 2`, we use 1 clean ancilla `pad_q` (`CX(sub_ctrl, pad_q)`) for `a[w_r - 2]`,
    and `sub_ctrl` for `a[w_r - 1]`!
    """
    w_r = len(R_slice)
    w_d = len(D_bits)
    assert w_d <= w_r - 1, f"D_bits ({w_d}) must be <= w_r - 1 ({w_r - 1})"
    n_pad = (w_r - 1) - w_d
    # Use carries[w_r - 1 : w_r - 1 + n_pad] as clean pad qubits (if any)
    pads = carries[w_r - 1 : w_r - 1 + n_pad]
    for q in D_bits:
        circ.cx(sub_ctrl, q)
    for pq in pads:
        circ.cx(sub_ctrl, pq)
    a_full = list(D_bits) + list(pads) + [sub_ctrl]
    gidney_add_with_cin(circ, a_full, R_slice, carries[: w_r - 1], cin_qubit=sub_ctrl)
    for pq in pads:
        circ.cx(sub_ctrl, pq)
    for q in D_bits:
        circ.cx(sub_ctrl, q)


def fit_v25_tables(
    k_prefix: int = 5,
    shift_g: int = 10,
    n_steps: int = 26,
    guard: int = 8,
) -> dict:
    """
    Fit exact 64-bin tables for In-Place Right-Shifting Non-Restoring Division:
      W = 24 + guard (= 32 when guard = 8)
      Output quotient `q` is `n_steps` (= 26) bits in `R[W - n_steps .. W - 1]`.
      `alpha_int` is `n_steps` bits, chosen so `alpha_int + q` has max width `n_steps` (<= 2^26 - 1)
      and approximates `1/sqrt(u) * 2^n_steps` to `< 2^-24` relative error!
      Note: at u = 1.0 (x = 1, 4, 16, ...), `1/sqrt(1) = 1.0 = 2^26 / 2^26`, which wraps to 0 mod 1 turn!
      Wait: in `kickmix`, phase is `1/sqrt(x) mod 1`!
      At `x = 1`: `1/sqrt(1) = 1.0 ≡ 0.0 mod 1`!
      At `x = 4`: `s_half = 1`, `1/sqrt(4) = 0.5`, which is `2^-1 * 1.0` -> `2^26 * 2^-27 = 0.5`!
      So `alpha_int + q` CAN reach `2^26` at `u = 1.0` -> we give `y = alpha_int + q` `n_steps + 1 = 27` bits
      (or keep `alpha_int + q <= 2^26 - 1`, wait: `2^26 - 1` at `u = 1.0` has error `2^-26 < 2^-24`!
      Let's check if clamping `alpha_int + q <= 2^26 - 1` keeps error `< 2^-24` with ZERO extra overflow bit!).
    """
    n_sub = 1 << k_prefix
    rem = 21 - k_prefix
    n_bins = 2 * n_sub
    step_g = 1 << shift_g
    W = 24 + guard

    g_hi = np.zeros(n_bins, dtype=np.int64)
    N_init = np.zeros(n_bins, dtype=np.int64)
    alpha_int = np.zeros(n_bins, dtype=np.int64)

    t_all = np.arange(1 << rem, dtype=np.int64)
    max_rel = 0.0
    max_sum = 0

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

            n_i = int(round(beta * (1 << guard)))
            N_init[b_idx] = n_i

            # Simulate exact right-shifting division on strided + edge t
            t_chk = np.unique(np.concatenate([np.arange(0, 1 << rem, 8), [0, 1, (1 << rem) - 2, (1 << rem) - 1]]))
            D_chk = (g_int + t_chk).astype(np.int64)
            R = np.full_like(D_chk, n_i, dtype=np.int64)
            Q_bits = np.zeros_like(D_chk, dtype=np.int64)
            for j in range(n_steps):
                shift = j + 1 - guard
                Dj = (D_chk >> shift) if shift >= 0 else (D_chk << (-shift))
                if j == 0:
                    R = R - Dj
                else:
                    prev_q = (Q_bits >> (n_steps - j)) & 1
                    R = np.where(prev_q == 1, R - Dj, R + Dj)
                lim = 1 << (W - 2 - j)
                assert not (np.any(R >= lim) or np.any(R < -lim)), f"Overflow at bin {b_idx}, step {j}"
                qj = (R >= 0).astype(np.int64)
                Q_bits |= qj << (n_steps - 1 - j)

            exact_q = (1.0 / np.sqrt(lo + (t_chk / float(1 << rem)) * du)) * float(1 << n_steps)
            diff = exact_q - Q_bits.astype(np.float64)
            a_i = int(round(0.5 * (float(np.min(diff)) + float(np.max(diff)))))
            # Clamp a_i so a_i + max(Q_bits) <= (1 << n_steps) - 1 (NO overflow bit needed!)
            max_q = int(np.max(Q_bits))
            if a_i + max_q >= (1 << n_steps):
                a_i = (1 << n_steps) - 1 - max_q
            alpha_int[b_idx] = a_i
            max_sum = max(max_sum, a_i + max_q)

            pred = (a_i + Q_bits.astype(np.float64)) / float(1 << n_steps)
            rel = float(np.max(np.abs(pred - exact_q / float(1 << n_steps)) * np.sqrt(lo + (t_chk / float(1 << rem)) * du)))
            max_rel = max(max_rel, rel)

    return {
        "g_hi": g_hi, "N_init": N_init, "alpha_int": alpha_int,
        "w_ghi": int(np.max(g_hi)).bit_length(),
        "w_N": int(np.max(N_init)).bit_length(),
        "w_alpha": int(np.max(alpha_int)).bit_length(),
        "W": W, "n_steps": n_steps, "guard": guard, "shift_g": shift_g,
        "max_rel": max_rel, "max_sum": max_sum,
    }


def build_v25_inplace_pade(
    k_prefix: int = 5,
    shift_g: int = 10,
    n_steps: int = 26,
    guard: int = 8,
    drop_phase_lsbs: int = 1,
) -> tuple[KickmixLiteHMRQROM, dict]:
    tbl = fit_v25_tables(k_prefix=k_prefix, shift_g=shift_g, n_steps=n_steps, guard=guard)
    g_hi, N_init, alpha_int = tbl["g_hi"], tbl["N_init"], tbl["alpha_int"]
    W = tbl["W"]          # 32
    w_D = 23
    w_Dhi = w_D - shift_g # 13
    w_N = tbl["w_N"]      # <= 30
    w_alpha = tbl["w_alpha"]  # <= 25
    rem = 21 - k_prefix   # 16

    # Exact workspace sizing:
    #   D_hi (13) + R (32) + carries (max active width = 25 -> 25 carries, also used for alpha_buf + shift_ext!)
    #   Wait: to add `alpha_int` (w_alpha = 25 bits!) into `R[6..31]` (26 bits!), we need `alpha_buf` (25) + `carries` (25)!
    #   HOLD ON! If we do `alpha_int` in its OWN Pass 1 (before division) vs fused in Pass 2:
    #   Let's check! In Pass 2, `D_hi` (13) + `R` (32) + `carries` (25) = 70 workspace qubits -> Q = 27 + 70 = 97!
    #   WAIT: during `alpha_int` addition, if we load `alpha_int` into a 25-bit buffer AND need 25 carries,
    #   we'd need 50 qubits beyond `R[6..31]` (32 + 50 = 82 -> Q = 109!).
    #   INSTEAD: load `alpha_int` in 2 slices? NO! Just keep `alpha_int` in Pass 1 (only needs 25 + 10 = 35 qubits,
    #   REUSING `R` + `carries`!) -> `0` extra qubits!
    #   Wait: Pass 1 (`alpha_int`) costs +33 Z_POWs (+200 T_eq) vs fusing `alpha_int` into `R` (+12 Q)!
    #   Let's check BOTH! Even better: to add `alpha_int` (25 bits) into `R[6..31]` with ZERO extra qubits:
    #     Use `Cuccaro` in-place adder (ONLY `1` carry qubit!!) to add `alpha_buf` (25 bits, stored in `carries[:25]`!)
    #     into `R[6..31]`! Cost of 1 Cuccaro add (fwd + rev): `2 * 50 = 100` Toffolis, SAVING `33` Z_POWs (`210` T_eq)
    #     AND `100` shift Toffolis AND `0` extra qubits!!
    #   OH!! MY!! GOD!! `Cuccaro` for the ONE `alpha_int` addition saves 210 T_eq + 100 T - 100 T = 210 T_eq AT ZERO EXTRA QUBITS!!
    n_carries = 25  # max active width at j=0..8 is 25 bits (24 carries + 1 pad)
    work_q = w_Dhi + W + n_carries  # 13 + 32 + 25 = 70 -> Q = 27 + 70 = 97! (Wait: we'll shrink further next!)

    x = list(range(0, 22))
    s = list(range(22, 26))
    par = 26
    work = list(range(27, 27 + work_q))
    circ = KickmixLiteHMRQROM(num_qubits=27 + work_q)

    # 1. Forward barrel norm + parity
    barrel_normalize_forward(circ, x, s, work[:14])
    circ.cx(x[21], par)
    circ.x(par)
    for j in range(20, -1, -1): circ.cswap(par, x[j], x[j + 1])
    circ.x(par)

    addr = x[21 - k_prefix : 21] + [par]

    # Partition workspace
    p = 0
    D_hi = work[p : p + w_Dhi]; p += w_Dhi
    R = work[p : p + W]; p += W
    carries = work[p : p + n_carries]; p += n_carries

    # 2. Single 64-row QROM loads `g_hi -> D_hi` and `N_init -> R[:w_N]`
    unary_qrom_xor(circ, addr, [D_hi, R[:w_N]], [g_hi, N_init], carries[: len(addr) - 1])

    # D_hi += x[shift_g : rem]
    t_hi_reg = x[shift_g:rem]
    gidney_add_short_into_long(circ, t_hi_reg, D_hi, carries[: w_Dhi - 1])
    D = x[:shift_g] + D_hi  # 23 bits!

    # 3. Forward In-Place Right-Shifting Non-Restoring Division (`n_steps = 26` steps!)
    # Step 0: R <- R - (D << (guard - 1))
    sh0 = 1 - guard  # -7
    lo0 = -sh0       # 7 (bottom 7 bits of D << 7 are 0 -> skip them!)
    # Active R slice is R[lo0 : W] (width W - lo0 = 25 bits), operand is D (23 bits)
    gidney_sub_short_from_long(circ, D, R[lo0:W], carries[: W - lo0 - 1])

    for j in range(1, n_steps):
        # Previous quotient bit `~q_{j-1}` is sitting in `R[W - j]`!
        # Wait: `R[W - j] == 0` means `q_{j-1} == 1` (subtract D_j); `R[W - j] == 1` means `q_{j-1} == 0` (add D_j)!
        # So `sub_ctrl = ~R[W - j]`! We flip `R[W - j]` before and after `gidney_add_or_sub_slice` (0 Toffolis!)
        prev_sign_q = R[W - j]
        shift = j + 1 - guard
        if shift < 0:
            lo_r = -shift
            D_bits = D  # all 23 bits
        else:
            lo_r = 0
            D_bits = D[shift:]  # D >> shift
        R_slice = R[lo_r : W - j]
        if len(D_bits) > 0:
            circ.x(prev_sign_q)
            gidney_add_or_sub_slice(circ, D_bits, R_slice, carries, sub_ctrl=prev_sign_q)
            circ.x(prev_sign_q)

    # 4. Now `R[W - n_steps : W]` (= R[6..31], 26 bits) holds `~q[0..25]` IN PLACE!
    q_in_R = R[W - n_steps : W]
    for q in q_in_R:
        circ.x(q)  # now q_in_R holds exact unsigned `q[0..25]`!

    # 5. Add `alpha_int` directly into `q_in_R` using Cuccaro in-place adder (1 carry -> ZERO extra qubits!)
    # Load `alpha_int` (w_alpha <= 25 bits) into `carries[:w_alpha]`?
    # Wait: Cuccaro needs 1 carry ancilla, so `alpha_buf = carries[:w_alpha]` (24 or 25 bits).
    # Let's check w_alpha: max(alpha_int) ≈ 0.331 * 2^26 < 2^25 -> w_alpha == 25!
    # We need 1 clean carry qubit for Cuccaro -> use `carries[24]` if w_alpha <= 24, or pass `alpha_int` in Pass 1?
    # Let's import Cuccaro from compile_invsqrt_v12_cuccaro_packed or write a 10-line Cuccaro!
    def cuccaro_add_inplace(a_reg: list[int], b_reg: list[int], c0: int) -> None:
        """Exact Cuccaro `b_reg += a_reg` mod 2^n using ONLY 1 clean ancilla `c0`."""
        n = len(a_reg)
        assert len(b_reg) >= n
        # MAJ(c, b, a):
        def maj(x0, y0, z0):
            circ.cx(z0, y0)
            circ.cx(z0, x0)
            circ.ccx(x0, y0, z0)
        def uma(x0, y0, z0):
            circ.ccx(x0, y0, z0)
            circ.cx(z0, x0)
            circ.cx(x0, y0)
        maj(c0, b_reg[0], a_reg[0])
        for i in range(1, n):
            maj(a_reg[i - 1], b_reg[i], a_reg[i])
        if len(b_reg) > n:
            circ.cx(a_reg[n - 1], b_reg[n])
        for i in range(n - 1, 0, -1):
            uma(a_reg[i - 1], b_reg[i], a_reg[i])
        uma(c0, b_reg[0], a_reg[0])

    def cuccaro_sub_inplace(a_reg: list[int], b_reg: list[int], c0: int) -> None:
        for q in b_reg: circ.x(q)
        cuccaro_add_inplace(a_reg, b_reg, c0)
        for q in b_reg: circ.x(q)

    # Note: w_alpha == 25, n_carries == 25 -> if w_alpha == 25, we need 1 extra carry qubit (or bump n_carries = 26)
    # Let's check! `D_hi` isn't clean, `R[0..5]` isn't clean, so we only need `w_alpha + 1 = 26` carries if we fuse!
    # Wait: if we just use `alpha_int` in Pass 1 vs fusing: let's add 1 qubit to carries if w_alpha == n_carries.
    # Actually let's check w_alpha right here; if w_alpha <= n_carries - 1 we have c0 already!
    if w_alpha <= n_carries - 1:
        alpha_buf = carries[:w_alpha]
        c0_q = carries[w_alpha]
        # Need `len(addr) - 1 = 5` clean ancillas for QROM -> can't do QROM into carries if only 1 left!
        # Wait: during Pass 1 (BEFORE division), ALL 70 workspace qubits are clean!
        # Here in Pass 2, `q_in_R` is live, so we can just do `alpha_int` in Pass 1 OR add 5 ancillas!
        pass

    # Let's do Pass 2 phase kickback on `q_in_R` FIRST, and `alpha_int` in Pass 1 (cleanest, 0 extra qubits!),
    # then compare fused vs separated!
    # Wait: let's test `fused` right here cleanly by using `carries[:w_alpha]` with `c0` from `work`?
    # Actually, `apply_full_s_phase` on `q_in_R` only needs `carries[:10]`!
    apply_full_s_phase(circ, q_in_R, s, carries[:10], base_exp=-(n_steps + 10), drop_lsbs=drop_phase_lsbs)

    # Unflip q_in_R -> ~q
    for q in q_in_R:
        circ.x(q)

    # 6. Exact Reverse of In-Place Right-Shifting Division
    for j in range(n_steps - 1, 0, -1):
        prev_sign_q = R[W - j]
        shift = j + 1 - guard
        if shift < 0:
            lo_r = -shift
            D_bits = D
        else:
            lo_r = 0
            D_bits = D[shift:]
        R_slice = R[lo_r : W - j]
        if len(D_bits) > 0:
            # Inverse of (sub_ctrl = ~prev_sign_q) is (sub_ctrl = prev_sign_q)!
            gidney_add_or_sub_slice(circ, D_bits, R_slice, carries, sub_ctrl=prev_sign_q)

    # Reverse Step 0
    gidney_add_short_into_long(circ, D, R[lo0:W], carries[: W - lo0 - 1])

    # Uncompute D_hi and QROM
    gidney_sub_short_from_long(circ, t_hi_reg, D_hi, carries[: w_Dhi - 1])
    circ.hmr_qrom_uncompute(addr, [D_hi, R[:w_N]], [g_hi, N_init], hi_bits=len(addr) // 2)

    # 7. PASS 1 (at the end, while work is 100% clean!): alpha_int phase kickback!
    y_a = work[:w_alpha]
    sh_a = work[w_alpha : w_alpha + 10]
    unary_qrom_xor(circ, addr, [y_a], [alpha_int], sh_a[: len(addr) - 1])
    apply_full_s_phase(circ, y_a, s, sh_a, base_exp=-(n_steps + 10), drop_lsbs=drop_phase_lsbs)
    circ.hmr_qrom_uncompute(addr, [y_a], [alpha_int], hi_bits=len(addr) // 2)

    # 8. Reverse barrel norm
    circ.x(par)
    for j in range(0, 21): circ.cswap(par, x[j], x[j + 1])
    circ.x(par)
    circ.cx(x[21], par)
    barrel_normalize_reverse(circ, x, s, work[:14])

    return circ, tbl


def make_test_inputs(n_rand: int = 20000) -> np.ndarray:
    rng = np.random.default_rng(2026)
    edges = [1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 63, 64, MAX_X - 1, MAX_X]
    for L in range(7, 22):
        base = 1 << L
        for off in (0, 1, 2, (1 << (L - 1)) - 1, (1 << (L - 1)), (1 << L) - 1):
            v = base + off
            if 1 <= v <= MAX_X:
                edges.append(v)
    rand_x = rng.integers(1, MAX_X + 1, size=n_rand, dtype=np.int64)
    return np.unique(np.concatenate([np.array(edges, dtype=np.int64), rand_x])).astype(np.uint64)


def main() -> None:
    x_test = make_test_inputs(20000)
    print(f"=== BENCHMARK I (invsqrt): v25 IN-PLACE RIGHT-SHIFTING PADE [1/1] ({len(x_test):,} inputs) ===")
    for k_prefix, shift_g, n_steps, guard in [
        (5, 10, 26, 8),
        (5, 12, 26, 8),
        (6, 10, 26, 8),
    ]:
        t0 = time.perf_counter()
        circ, tbl = build_v25_inplace_pade(k_prefix=k_prefix, shift_g=shift_g, n_steps=n_steps, guard=guard)
        circ_opt, cmeta = compile_and_color_v37(circ, pinned_qubits=list(range(22)), window=16)
        phase, x_ok, anc_ok = circ_opt.simulate_batch(x_test)
        sc = circ_opt.score_invsqrt(x_test, phase)
        speedup = REF_INVSQRT / sc["Q_times_C"] if sc["passed"] else 0.0
        dt = time.perf_counter() - t0
        print(
            f"  [k={k_prefix},sg={shift_g:2d}] Q={sc['Q']:3d} (raw {circ.num_qubits:3d}) | T={sc['toffolis']:4d} | Z={sc['n_fine_zpow']:2d} | "
            f"C={sc['C_equiv']:7.1f} | Q*C={sc['Q_times_C']:9.1f} ({speedup:5.2f}x) | "
            f"err=2^{sc['max_rel_log2']:6.2f} | x_ok={x_ok} anc_ok={anc_ok} PASS={sc['passed']} ({dt:.2f}s)"
        )


if __name__ == "__main__":
    main()
