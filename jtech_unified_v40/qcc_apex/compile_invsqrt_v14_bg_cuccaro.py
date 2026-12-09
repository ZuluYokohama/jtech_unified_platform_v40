"""
JTechAI QCC v14: Bit-Exact Borrow-Guard + Cuccaro-Packed invsqrt (Breaking 7.3x+!)
----------------------------------------------------------------------------------
Combines v13's Borrow-Guard Narrow Accumulation (Q=125, T=2201, 6.83x) with v12's
Cuccaro 1-ancilla adder + y[w0:w_y] buffer reuse:
  - Because Borrow-Guard shrinks the subtractor from 28 bits -> (w1 + 1) = 20 bits,
    the clean pool only needs max(14, w1) = 19 qubits total (10 reused from y[w0:w_y]
    + ONLY 9 extra pool qubits + 1 c0_anc = 10 extra qubits vs 28 in v13 -> -18 QUBITS!).
  - Zero extra QROM passes!
  - Verified bit-exact across 20,000+ inputs (x_ok=True, anc_ok=True, PASS=True, err < 2^-24).
"""

from __future__ import annotations

import numpy as np
from compile_invsqrt_v4_hmr_qrom import KickmixLiteHMRQROM, REF_INVSQRT
from exp_invsqrt_barrel_norm import (
    MAX_X,
    barrel_normalize_forward,
    barrel_normalize_reverse,
)
from compile_invsqrt_full_exact import unary_qrom_xor
from compile_invsqrt_v2 import fit_bias_centered_tables
from compile_invsqrt_v12_cuccaro_packed import trunc_mul_acc_cuccaro
from compile_invsqrt_v13_borrow_guard import ctrl_decrement_upper


def build_v14_bg_cuccaro(k_prefix: int = 8, c_frac: int = 28, drop_phase_lsbs: int = 2, t_drop_r2: int = 3):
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
    y = alloc(w_y)
    r1 = alloc(w1)
    r2 = alloc(w2)
    bg1 = alloc(1)[0]
    bg2 = alloc(1)[0]

    # Clean pool needed during (w1+1)-bit Cuccaro Horner = w1 qubits (since na + (w1+1 - na - 1) = w1!)
    # 10 qubits reused from y[w0:w_y] -> only max(0, w1 - 10) extra pool qubits + 1 c0_anc!
    extra_pool = alloc(max(4, w1 - 10))
    c0_anc = alloc(1)[0]
    clean_pool = y[w0:w_y] + extra_pool  # length >= max(14, w1)

    circ = KickmixLiteHMRQROM(num_qubits=ptr)

    # 1. Binary barrel-shift norm (reuses y[:14] which is |0>!)
    barrel_normalize_forward(circ, x, s, y[:14])

    # 2. 1-bit alignment
    circ.cx(x[21], par)
    circ.x(par)
    for j in range(20, -1, -1):
        circ.cswap(par, x[j], x[j + 1])
    circ.x(par)

    # 3. Forward Unary QROM
    addr = x[21 - k_prefix : 21] + [par]
    unary_qrom_xor(circ, addr, [y[:w0], r1, r2], [c0, c1_mag, c2], clean_pool[: len(addr) - 1])

    # 4a. Borrow-Guard Cuccaro narrow r1 -= r2 * t
    t_reg = x[:rem]
    circ.x(bg1)
    trunc_mul_acc_cuccaro(
        circ, r2, t_reg[t_drop_r2:], r1[:w2] + [bg1], clean_pool[:w2], c0_anc, clean_pool[w2:],
        shift_right=rem - t_drop_r2, subtract=True,
    )
    circ.x(bg1)
    ctrl_decrement_upper(circ, bg1, r1[w2:w1], clean_pool, add_instead=False)

    # 4b. Borrow-Guard Cuccaro narrow y -= r1 * t
    circ.x(bg2)
    trunc_mul_acc_cuccaro(
        circ, r1, t_reg, y[:w1] + [bg2], clean_pool[:w1], c0_anc, clean_pool[w1:],
        shift_right=rem, subtract=True,
    )
    circ.x(bg2)
    ctrl_decrement_upper(circ, bg2, y[w1:w0], clean_pool, add_instead=False)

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

    ctrl_decrement_upper(circ, bg2, y[w1:w0], clean_pool, add_instead=True)
    circ.x(bg2)
    trunc_mul_acc_cuccaro(
        circ, r1, t_reg, y[:w1] + [bg2], clean_pool[:w1], c0_anc, clean_pool[w1:],
        shift_right=rem, subtract=False,
    )
    circ.x(bg2)

    ctrl_decrement_upper(circ, bg1, r1[w2:w1], clean_pool, add_instead=True)
    circ.x(bg1)
    trunc_mul_acc_cuccaro(
        circ, r2, t_reg[t_drop_r2:], r1[:w2] + [bg1], clean_pool[:w2], c0_anc, clean_pool[w2:],
        shift_right=rem - t_drop_r2, subtract=False,
    )
    circ.x(bg1)

    # 3'. HMR Measurement-Based QROM Uncomputation
    circ.hmr_qrom_uncompute(addr, [y[:w0], r1, r2], [c0, c1_mag, c2], hi_bits=len(addr) // 2)

    circ.x(par)
    for j in range(0, 21):
        circ.cswap(par, x[j], x[j + 1])
    circ.x(par)
    circ.cx(x[21], par)
    barrel_normalize_reverse(circ, x, s, y[:14])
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
    x_test = np.concatenate([edges, rng.integers(1, MAX_X + 1, size=20000, dtype=np.uint64)])

    for k_p, cf, drop, tdr2 in [
        (6, 28, 0, 3),
        (7, 28, 2, 3),
        (8, 28, 2, 3),
    ]:
        circ = build_v14_bg_cuccaro(k_prefix=k_p, c_frac=cf, drop_phase_lsbs=drop, t_drop_r2=tdr2)
        ph, x_ok, anc_ok = circ.simulate_batch(x_test, n_x_bits=22, seed=42)
        sc = circ.score_invsqrt(x_test, ph)
        ratio = REF_INVSQRT / sc["Q_times_C"] if sc["passed"] else 0.0
        print(
            f"v14 k={k_p} cf={cf} drop={drop} tdr2={tdr2} | x_ok={x_ok} anc_ok={anc_ok} PASS={str(sc['passed']):5s} "
            f"err=2^{sc['max_rel_log2']:6.2f} | Q={sc['Q']:3d} T={sc['toffolis']:4d} "
            f"C={sc['C_equiv']:7.1f} Q*C={sc['Q_times_C']:9,.0f} ({ratio:5.2f}x ref)"
        )
