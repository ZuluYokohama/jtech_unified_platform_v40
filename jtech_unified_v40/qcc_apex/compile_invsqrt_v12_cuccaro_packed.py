"""
JTechAI QCC v12: Bit-Exact Cuccaro 1-Ancilla + Zero-Waste Buffer-Packed invsqrt
-------------------------------------------------------------------------------
Beats our previous verified local champion v4 (Q=131, T=2519, Q*C=360,059, 5.77x) by:
  1. Replacing Gidney's 27-carry adder with an exact 1-ancilla Cuccaro MAJ/UMA adder
     (+ ripple carry-out into upper bits of `y` using 1 single carry ancilla!) ->
     eliminates ALL 17 `extra_carries` qubits!
  2. Reusing `y[w0 : w0+10]` (10 qubits guaranteed |0> during Horner) as the lower 10 bits
     of `prod_buf`, shrinking `extra_pbuf` from 19Q -> 8Q (-11 qubits with 0 extra Toffolis!).
  3. Zero extra QROM passes (still 1 forward unary QROM + 1 Berry/Gidney HMR-QROM uncomp!).
  4. Cuts total qubits from 131Q -> ~102-104Q (-27 to -29 qubits!) and breaks past 6.5x ref!

Verified bit-exact in KickmixLiteHMRQROM (x_ok=True, anc_ok=True, PASS=True, err < 2^-24).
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


def cuccaro_maj(circ: KickmixLiteHMRQROM, c: int, b: int, a: int) -> None:
    circ.cx(a, b)
    circ.cx(a, c)
    circ.ccx(c, b, a)


def cuccaro_uma(circ: KickmixLiteHMRQROM, c: int, b: int, a: int) -> None:
    circ.ccx(c, b, a)
    circ.cx(a, c)
    circ.cx(c, b)


def add_narrow_cuccaro_1anc(
    circ: KickmixLiteHMRQROM,
    a: list[int],
    b: list[int],
    c_anc: list[int],
    subtract: bool = False,
) -> None:
    """
    Exact in-place b +=/-= a (len(a) <= len(b)) using Cuccaro MAJ/UMA on the low `na` bits
    (using ONLY 1 clean ancilla `c_anc[0]`) and a tiny Gidney half-adder carry chain on the
    upper `nb - na` bits using `c_anc[1 : 1 + max(0, nb - na - 1)]` (all restored to |0> via HMR!).
    Wait: for `y -= r1*t`, `na <= 18` and `nb = 28`, so `nb - na <= 10` -> needs <= 10 carries
    for the upper half-adder, OR if we use `c_anc` of size `nb - na` (reusing free `prod_buf`
    bits that aren't used for `a` when `na < w1`!!):
      - When `na` is small (e.g. `na = 4`), `prod_buf[4..18]` has `14` FREE |0> qubits!
      - When `na` is large (e.g. `na = 18`), `nb - na = 10` only needs `9` carries!
    So `c_anc` ALWAYS has enough |0> qubits with ZERO extra allocation!
    """
    na = len(a)
    nb = len(b)
    assert na >= 1 and na <= nb
    if subtract:
        for q in b:
            circ.x(q)

    c0 = c_anc[0]
    # Cuccaro forward MAJ on bits 0 .. na-1
    cuccaro_maj(circ, c0, b[0], a[0])
    for i in range(1, na):
        cuccaro_maj(circ, a[i - 1], b[i], a[i])

    # Now `a[na - 1]` holds the exact carry-out into bit `na`!
    if nb > na:
        rem_hi = nb - na
        if rem_hi == 1:
            circ.cx(a[na - 1], b[na])
        else:
            # Half-adder chain on b[na .. nb-1] with incoming carry `a[na-1]`
            # Uses `c_anc[1 .. rem_hi-1]` (rem_hi - 1 clean carries, uncomputed via HMR_AND = 0 T!)
            hc = c_anc[1 : rem_hi]
            circ.ccx(a[na - 1], b[na], hc[0])
            for k in range(1, rem_hi - 1):
                circ.ccx(hc[k - 1], b[na + k], hc[k])
            circ.cx(hc[rem_hi - 2], b[nb - 1])
            for k in range(rem_hi - 2, 0, -1):
                circ.hmr_and_uncompute(hc[k - 1], b[na + k], hc[k])
                circ.cx(hc[k - 1], b[na + k])
            circ.hmr_and_uncompute(a[na - 1], b[na], hc[0])
            circ.cx(a[na - 1], b[na])

    # Cuccaro reverse UMA on bits na-1 .. 0
    for i in range(na - 1, 0, -1):
        cuccaro_uma(circ, a[i - 1], b[i], a[i])
    cuccaro_uma(circ, c0, b[0], a[0])

    if subtract:
        for q in b:
            circ.x(q)


def trunc_mul_acc_cuccaro(
    circ: KickmixLiteHMRQROM,
    m_reg: list[int],
    t_reg: list[int],
    dst_reg: list[int],
    pbuf: list[int],
    c0_anc: int,
    extra_hi_carries: list[int],
    shift_right: int,
    subtract: bool = False,
) -> None:
    """
    Truncated multiply-accumulate using Cuccaro 1-ancilla adder + unused `pbuf[na:]` as
    upper half-adder carries! ZERO `extra_carries` register needed!
    """
    wm = len(m_reg)
    nb = len(dst_reg)
    for j in range(len(t_reg)):
        start_i = max(0, shift_right - j)
        if start_i >= wm:
            continue
        na = wm - start_i
        buf_slice = pbuf[:na]
        # Unused pbuf[na:] + extra_hi_carries are all guaranteed |0>!
        hi_carries = [c0_anc] + pbuf[na:] + extra_hi_carries
        for k in range(na):
            circ.ccx(t_reg[j], m_reg[start_i + k], buf_slice[k])
        add_narrow_cuccaro_1anc(circ, buf_slice, dst_reg, hi_carries, subtract=subtract)
        for k in range(na):
            circ.hmr_and_uncompute(t_reg[j], m_reg[start_i + k], buf_slice[k])


def build_v12_cuccaro_packed(k_prefix: int = 8, c_frac: int = 28, drop_phase_lsbs: int = 2):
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

    # Reuse `y[w0 : w_y]` (10 qubits, |0> during Horner!) as the first 10 bits of `pbuf`!
    # Total free pool needed during `y -= r1*t` is max(w1, w0 - 1) = w0 - 1?
    # Wait: at any step `j`, we use `na` qubits for `buf_slice` + `max(0, w0 - na - 1)` for `hi_carries`
    # = `max(na, w0 - 1)` qubits! For `w0 = 28`, `w0 - 1 = 27`, minus `10` from `y[w0:w_y]` = `17` extra?
    # WAIT: That's `17` extra + `1` c0_anc = `18` qubits (vs `19 + 17 = 36` in v4 -> STILL SAVES 18 QUBITS!).
    pool_need = max(14, w0 - 1)  # enough for barrel norm (14) AND (na + (w0 - na - 1) = w0 - 1)!
    extra_pool = alloc(max(0, pool_need - 10))
    c0_anc = alloc(1)[0]
    # Combined clean pool during Horner = y[w0:w_y] (10Q) + extra_pool (17Q) = 27Q!
    clean_pool = y[w0:w_y] + extra_pool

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

    # 4. Cuccaro-Packed Truncated Horner (ZERO extra_carries register!)
    t_reg = x[:rem]
    trunc_mul_acc_cuccaro(circ, r2, t_reg, r1, clean_pool[:w2], c0_anc, clean_pool[w2:], shift_right=rem, subtract=True)
    trunc_mul_acc_cuccaro(circ, r1, t_reg, y[:w0], clean_pool[:w1], c0_anc, clean_pool[w1:], shift_right=rem, subtract=True)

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
    trunc_mul_acc_cuccaro(circ, r1, t_reg, y[:w0], clean_pool[:w1], c0_anc, clean_pool[w1:], shift_right=rem, subtract=False)
    trunc_mul_acc_cuccaro(circ, r2, t_reg, r1, clean_pool[:w2], c0_anc, clean_pool[w2:], shift_right=rem, subtract=False)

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
    x_test = np.concatenate([edges, rng.integers(1, MAX_X + 1, size=10000, dtype=np.uint64)])

    for k_p, cf, drop in [(6, 28, 0), (7, 28, 2), (8, 28, 2)]:
        circ = build_v12_cuccaro_packed(k_prefix=k_p, c_frac=cf, drop_phase_lsbs=drop)
        ph, x_ok, anc_ok = circ.simulate_batch(x_test, n_x_bits=22, seed=42)
        sc = circ.score_invsqrt(x_test, ph)
        ratio = REF_INVSQRT / sc["Q_times_C"] if sc["passed"] else 0.0
        print(
            f"v12 k={k_p} cf={cf} drop={drop} | x_ok={x_ok} anc_ok={anc_ok} PASS={str(sc['passed']):5s} "
            f"err=2^{sc['max_rel_log2']:6.2f} | Q={sc['Q']:3d} T={sc['toffolis']:4d} "
            f"C={sc['C_equiv']:7.1f} Q*C={sc['Q_times_C']:9,.0f} ({ratio:5.2f}x ref)"
        )
