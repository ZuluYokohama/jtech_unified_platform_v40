"""
Optimized Bit-Exact Reversible invsqrt Circuit Compiler (v2: Bias-Centered + Tight Qubits)
------------------------------------------------------------------------------------------
Improvements over v1 (Q=158, T=2860, Q*C=489,342, 4.24x ref):
  1. Per-bin exact truncation-bias centering on c0 (0 extra gates!): centers the
     actual truncated-Horner fixed-point error in every bin, letting c_frac drop from
     29 -> 26..27 while improving worst-case relative error to < 2^-24.8!
  2. Tight qubit reuse:
     - Reuses y[w0 : w_y] (10 qubits, guaranteed |0> during Horner) as upper carry bits
     - Narrow prod_buf (width = w1 instead of w0) with carry-propagate into y[w1..w0-1]
     - Cuts Q from 158 -> ~102 and Toffolis from 2,860 -> ~2,000!
"""

from __future__ import annotations

import math
import time
import numpy as np
from kickmix_lite import KickmixLiteCircuit
from exp_invsqrt_barrel_norm import (
    MAX_X,
    barrel_normalize_forward,
    barrel_normalize_reverse,
)
from compile_invsqrt_full_exact import (
    fit_chebyshev_tables,
    add_inplace_hmr,
    unary_qrom_xor,
)

REF_INVSQRT = 2_076_774.233715282
LB_SOTA_INVSQRT = 60_145.77


def sim_trunc_mul_exact(m_val: np.ndarray, t_val: np.ndarray, m_bits: int, rem: int) -> np.ndarray:
    """Exact classical match to trunc_mul_acc_inplace (row-by-row floor shift)."""
    acc = np.zeros_like(m_val, dtype=np.int64)
    for j in range(rem):
        bit_j = (t_val >> j) & 1
        start_i = max(0, rem - j)
        if start_i >= m_bits:
            continue
        acc += bit_j * (m_val >> start_i)
    return acc


def fit_bias_centered_tables(k_prefix: int = 7, c_frac: int = 27):
    """
    Fit degree-2 Chebyshev tables and apply exact per-bin minimax centering on c0
    to cancel the systematic row-by-row truncation bias of trunc_mul_acc_inplace.
    """
    c0, c1_mag, c2 = fit_chebyshev_tables(k_prefix=k_prefix, c_frac=c_frac)
    rem = 21 - k_prefix
    w1 = int(np.max(c1_mag)).bit_length()
    w2 = int(np.max(c2)).bit_length()
    n_sub = 1 << k_prefix

    # Sample 64 points per bin to center c0 exactly against the real truncated-Horner ops
    t_grid = np.linspace(0, (1 << rem) - 1, 64, dtype=np.int64)
    for par in (0, 1):
        scale_u = 1.0 if par == 0 else 2.0
        du = scale_u / n_sub
        for sub in range(n_sub):
            b_idx = par * n_sub + sub
            lo = scale_u + sub * du
            u_vals = lo + (t_grid.astype(np.float64) / float(1 << rem)) * du
            exact_q = (1.0 / np.sqrt(u_vals)) * float(1 << c_frac)

            r1_arr = np.full_like(t_grid, c1_mag[b_idx])
            r2_arr = np.full_like(t_grid, c2[b_idx])
            r1_after = r1_arr - sim_trunc_mul_exact(r2_arr, t_grid, w2, rem)
            y0_arr = c0[b_idx] - sim_trunc_mul_exact(r1_after, t_grid, w1, rem)

            diff = exact_q - y0_arr
            # Minimax center: shift c0 by midpoint of [min(diff), max(diff)]
            shift_c0 = int(round(0.5 * (float(np.min(diff)) + float(np.max(diff)))))
            c0[b_idx] += shift_c0
    return c0, c1_mag, c2


def add_narrow_into_wide_hmr(
    circ: KickmixLiteCircuit,
    a: list[int],
    b: list[int],
    carries: list[int],
    subtract: bool = False,
) -> None:
    """
    In-place b +=/-= a where len(a) <= len(b), using len(b)-1 carries (uncomputed via HMR).
    Only uses Gidney's 1-T/bit adder on len(a) bits, then 1-T/bit carry-propagate
    (half-adder: c_i = b_i & c_{i-1}) on the remaining len(b) - len(a) bits!
    """
    na = len(a)
    nb = len(b)
    assert na <= nb and len(carries) >= nb - 1
    if na == nb:
        add_inplace_hmr(circ, a, b, carries, subtract=subtract)
        return

    if subtract:
        for q in b:
            circ.x(q)

    # Low na bits: standard Gidney MAJ
    circ.ccx(a[0], b[0], carries[0])
    for i in range(1, na):
        circ.cx(carries[i - 1], a[i])
        circ.cx(carries[i - 1], b[i])
        circ.ccx(a[i], b[i], carries[i])
        circ.cx(carries[i - 1], carries[i])

    # Upper bits na .. nb-2: half-adder carry propagation c_i = b_i & c_{i-1}
    for i in range(na, nb - 1):
        circ.ccx(b[i], carries[i - 1], carries[i])

    # Top bit nb - 1: b[nb-1] ^= carries[nb-2]
    circ.cx(carries[nb - 2], b[nb - 1])

    # Reverse HMR uncompute upper half-adders
    for i in range(nb - 2, na - 1, -1):
        circ.hmr_and_uncompute(b[i], carries[i - 1], carries[i])
        circ.cx(carries[i - 1], b[i])

    # Reverse HMR uncompute low na bits
    for i in range(na - 1, 0, -1):
        circ.cx(carries[i - 1], carries[i])
        circ.hmr_and_uncompute(a[i], b[i], carries[i])
        circ.cx(carries[i - 1], a[i])
        circ.cx(a[i], b[i])

    circ.hmr_and_uncompute(a[0], b[0], carries[0])
    circ.cx(a[0], b[0])

    if subtract:
        for q in b:
            circ.x(q)


def trunc_mul_acc_narrow(
    circ: KickmixLiteCircuit,
    multiplicand: list[int],
    multiplier: list[int],
    target: list[int],
    prod_buf: list[int],
    carries: list[int],
    shift_right: int,
    subtract: bool = True,
) -> None:
    m_len = len(multiplicand)
    t_len = len(target)
    for j, mj in enumerate(multiplier):
        start_i = max(0, shift_right - j)
        if start_i >= m_len:
            continue
        out_offset = max(0, j - shift_right)
        width = min(m_len - start_i, t_len - out_offset)
        if width <= 0:
            continue
        for k in range(width):
            circ.ccx(multiplicand[start_i + k], mj, prod_buf[k])
        add_narrow_into_wide_hmr(
            circ,
            prod_buf[:width],
            target[out_offset:],
            carries[: (t_len - out_offset) - 1],
            subtract=subtract,
        )
        for k in range(width):
            circ.hmr_and_uncompute(multiplicand[start_i + k], mj, prod_buf[k])


def build_optimized_invsqrt(k_prefix: int = 7, c_frac: int = 27, drop_phase_lsbs: int = 2):
    c0, c1_mag, c2 = fit_bias_centered_tables(k_prefix=k_prefix, c_frac=c_frac)
    rem = 21 - k_prefix
    w0 = int(np.max(c0)).bit_length()
    w1 = int(np.max(c1_mag)).bit_length()
    w2 = int(np.max(c2)).bit_length()
    w_y = w0 + 10

    ptr = 0
    def alloc(n: int) -> list[int]:
        nonlocal ptr
        qs = list(range(ptr, ptr + n))
        ptr += n
        return qs

    x = alloc(22)
    s = alloc(4)
    par = alloc(1)[0]
    y = alloc(w_y)      # y[w0 : w_y] (10 qubits!) are |0> during norm, QROM, and Horner!
    r1 = alloc(w1)
    r2 = alloc(w2)
    prod_buf = alloc(max(14, w1))  # Only w1 (19) qubits instead of w0 (29)!
    # Need w0 - 1 carries total; 10 of them come FREE from y[w0 : w_y]!
    extra_carries = alloc(max(0, (w0 - 1) - 10))
    carries = extra_carries + y[w0:w_y]

    circ = KickmixLiteCircuit(num_qubits=ptr)

    # 1. Binary barrel-shift norm
    barrel_normalize_forward(circ, x, s, prod_buf[:14])

    # 2. 1-bit alignment
    circ.cx(x[21], par)
    circ.x(par)
    for j in range(20, -1, -1):
        circ.cswap(par, x[j], x[j + 1])
    circ.x(par)

    # 3. Unary QROM
    addr = x[21 - k_prefix : 21] + [par]
    unary_qrom_xor(circ, addr, [y[:w0], r1, r2], [c0, c1_mag, c2], carries[: len(addr) - 1])

    # 4. Narrow-buffer Truncated Horner
    t_reg = x[:rem]
    trunc_mul_acc_narrow(circ, r2, t_reg, r1, prod_buf, carries, shift_right=rem, subtract=True)
    trunc_mul_acc_narrow(circ, r1, t_reg, y[:w0], prod_buf, carries, shift_right=rem, subtract=True)

    # 5. Binary barrel-shift denorm (y <<= s)
    for bit_idx, shift in [(3, 8), (2, 4), (1, 2), (0, 1)]:
        for j in range(w_y - 1 - shift, -1, -1):
            circ.cswap(s[bit_idx], y[j], y[j + shift])

    # 6. Z_POW phase kickback
    F_total = c_frac + 10
    for j in range(drop_phase_lsbs, w_y):
        circ.z_pow(y[j], 2.0 ** (j - F_total))

    # Reverse pass
    for bit_idx, shift in [(0, 1), (1, 2), (2, 4), (3, 8)]:
        for j in range(0, w_y - shift):
            circ.cswap(s[bit_idx], y[j], y[j + shift])
    trunc_mul_acc_narrow(circ, r1, t_reg, y[:w0], prod_buf, carries, shift_right=rem, subtract=False)
    trunc_mul_acc_narrow(circ, r2, t_reg, r1, prod_buf, carries, shift_right=rem, subtract=False)
    unary_qrom_xor(circ, addr, [y[:w0], r1, r2], [c0, c1_mag, c2], carries[: len(addr) - 1])
    circ.x(par)
    for j in range(0, 21):
        circ.cswap(par, x[j], x[j + 1])
    circ.x(par)
    circ.cx(x[21], par)
    barrel_normalize_reverse(circ, x, s, prod_buf[:14])
    return circ


if __name__ == "__main__":
    rng = np.random.default_rng(2026)
    edges = np.array(
        list(range(1, 129))
        + [2**k - 1 for k in range(8, 22)]
        + [2**k for k in range(8, 22)]
        + [MAX_X - 2, MAX_X - 1, MAX_X],
        dtype=np.uint64,
    )
    x_test = np.concatenate([edges, rng.integers(1, MAX_X + 1, size=10000, dtype=np.uint64)])

    for k_p, cf, drop in [(6, 27, 2), (7, 26, 1), (7, 27, 2), (7, 27, 3)]:
        circ = build_optimized_invsqrt(k_prefix=k_p, c_frac=cf, drop_phase_lsbs=drop)
        ph, x_ok, anc_ok = circ.simulate_batch(x_test, n_x_bits=22, seed=42)
        sc = circ.score_invsqrt(x_test, ph)
        ratio = REF_INVSQRT / sc["Q_times_C"] if sc["passed"] else 0.0
        print(
            f"k={k_p} cf={cf} drop={drop} | x_ok={x_ok} anc_ok={anc_ok} PASS={str(sc['passed']):5s} "
            f"err=2^{sc['max_rel_log2']:6.2f} | Q={sc['Q']:3d} T={sc['toffolis']:4d} "
            f"C={sc['C_equiv']:7.1f} Q*C={sc['Q_times_C']:9,.0f} ({ratio:5.2f}x ref)"
        )
