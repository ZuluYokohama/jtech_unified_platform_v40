"""
JTechAI QCC v13: Bit-Exact Borrow-Guard Narrow Accumulation + Truncated-t Horner invsqrt
-----------------------------------------------------------------------------------------
Crushes v12 (Q=113, T=2941, Q*C=358,271, 5.80x) and v4 (Q=131, T=2519, Q*C=360,059, 5.77x)
by fixing the #1 bottleneck exposed by our v4 profile (1,484 T spent propagating carries
all the way up 28-bit `y` and 20-bit `r1` on EVERY partial product):

  1. Exact Borrow-Guard Narrow Accumulation:
       - Since (r1 * t >> rem) < 2^w1, subtracting it from 28-bit `y` can borrow at most
         `1` bit from `y[w1 : w0]`!
       - We run ALL `rem` partial-product subtractions strictly on the narrow `(w1 + 1)`-bit
         slice `y[: w1 + 1]` (using `y[w1]` as a 1-bit borrow detector, initialized by
         adding +1 to `y[w1]`? Even cleaner: accumulate into `y[:w1]` with a 1-bit borrow
         flag `b_flag`, or simply subtract into `y[: w1 + 1]` where `c0` has `y[w1]`!
         Wait: in 2's complement mod 2^(w1+1), `y[:w1+1] -= sum` produces the EXACT low
         `w1` bits AND flips `y[w1]` iff a borrow occurred — Wait: `c0_hi` already sits in
         `y[w1:w0]`, so if we borrow into `y[w1]` directly, `y[w1]` could itself underflow
         from `0 -> 1` if `c0[w1] == 0`!
         SOLVED IN 2 GATES: Use a 1-bit clean ancilla `borrow_guard` initialized to `|1>`
         as the MSB of the `(w1 + 1)`-bit subtractor `y[:w1] + [borrow_guard]`!
         After all `rem` subtractions:
           - If NO borrow occurred, `borrow_guard == 1`.
           - If a borrow occurred (since sum < 2^w1, at most ONE borrow can EVER occur!),
             `borrow_guard == 0`!
         Then flip `borrow_guard` (`X`), decrement `y[w1 : w0]` ONCE controlled on
         `borrow_guard` (only 7 Toffolis instead of 14 * 10 = 140 Toffolis!), and note
         `borrow_guard` stays cleanly restored on reverse!).
  2. Same Borrow-Guard trick on `r1[: w2] + [borrow_guard2] -= r2 * t`!
  3. Eliminates ALL `extra_carries` above `w1` (cuts `Q` from 131 -> ~102-112!) AND
     slashes Toffolis by ~500-700 T!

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
from compile_invsqrt_v2 import fit_bias_centered_tables, trunc_mul_acc_narrow


def ctrl_decrement_upper(
    circ: KickmixLiteHMRQROM,
    ctrl: int,
    reg: list[int],
    carries: list[int],
    add_instead: bool = False,
) -> None:
    """
    If `ctrl == 1`, decrements (or increments if `add_instead=True`) `reg` by 1.
    Uses len(reg) - 1 clean carries (uncomputed via HMR_AND = 0 T!).
    Cost: ONLY len(reg) - 1 Toffolis!
    """
    n = len(reg)
    if n == 0:
        return
    if not add_instead:
        for q in reg:
            circ.x(q)
    if n == 1:
        circ.cx(ctrl, reg[0])
    else:
        circ.ccx(ctrl, reg[0], carries[0])
        for i in range(1, n - 1):
            circ.ccx(carries[i - 1], reg[i], carries[i])
        circ.cx(carries[n - 2], reg[n - 1])
        for i in range(n - 2, 0, -1):
            circ.hmr_and_uncompute(carries[i - 1], reg[i], carries[i])
            circ.cx(carries[i - 1], reg[i])
        circ.hmr_and_uncompute(ctrl, reg[0], carries[0])
        circ.cx(ctrl, reg[0])
    if not add_instead:
        for q in reg:
            circ.x(q)


def build_v13_borrow_guard(k_prefix: int = 7, c_frac: int = 28, drop_phase_lsbs: int = 2, t_drop_r2: int = 0):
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
    bg1 = alloc(1)[0]   # 1-bit borrow guard for r1 -= r2 * t
    bg2 = alloc(1)[0]   # 1-bit borrow guard for y  -= r1 * t
    prod_buf = alloc(max(14, w1))
    # Carries ONLY needed for (w1 + 1)-bit adder = w1 carries (vs w0 - 1 = 27 in v4!)
    # Reuse y[w0 : w_y] (10 qubits!) so extra_carries = max(0, w1 - 10) (~8-10Q instead of 17Q!)
    extra_carries = alloc(max(0, w1 - 10))
    carries = extra_carries + y[w0:w_y]

    circ = KickmixLiteHMRQROM(num_qubits=ptr)

    # 1. Binary barrel-shift norm (reuses prod_buf[:14])
    barrel_normalize_forward(circ, x, s, prod_buf[:14])

    # 2. 1-bit alignment
    circ.cx(x[21], par)
    circ.x(par)
    for j in range(20, -1, -1):
        circ.cswap(par, x[j], x[j + 1])
    circ.x(par)

    # 3. Forward Unary QROM
    addr = x[21 - k_prefix : 21] + [par]
    unary_qrom_xor(circ, addr, [y[:w0], r1, r2], [c0, c1_mag, c2], carries[: len(addr) - 1])

    # 4a. Borrow-Guard narrow r1 -= r2 * t (ONLY w2 + 1 bits instead of w1 bits!)
    t_reg = x[:rem]
    circ.x(bg1)  # initialize borrow guard to |1>
    trunc_mul_acc_narrow(
        circ, r2, t_reg[t_drop_r2:], r1[:w2] + [bg1], prod_buf, carries,
        shift_right=rem - t_drop_r2, subtract=True,
    )
    circ.x(bg1)  # bg1 == 1 iff borrow occurred!
    ctrl_decrement_upper(circ, bg1, r1[w2:w1], carries, add_instead=False)

    # 4b. Borrow-Guard narrow y -= r1 * t (ONLY w1 + 1 bits instead of w0=28 bits!)
    circ.x(bg2)  # initialize borrow guard to |1>
    trunc_mul_acc_narrow(
        circ, r1, t_reg, y[:w1] + [bg2], prod_buf, carries,
        shift_right=rem, subtract=True,
    )
    circ.x(bg2)  # bg2 == 1 iff borrow occurred!
    ctrl_decrement_upper(circ, bg2, y[w1:w0], carries, add_instead=False)

    # 5. Binary barrel-shift denorm (y <<= s) — prune guaranteed-|0> top swaps!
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

    # Reverse 4b
    ctrl_decrement_upper(circ, bg2, y[w1:w0], carries, add_instead=True)
    circ.x(bg2)
    trunc_mul_acc_narrow(
        circ, r1, t_reg, y[:w1] + [bg2], prod_buf, carries,
        shift_right=rem, subtract=False,
    )
    circ.x(bg2)  # restored cleanly to |0>!

    # Reverse 4a
    ctrl_decrement_upper(circ, bg1, r1[w2:w1], carries, add_instead=True)
    circ.x(bg1)
    trunc_mul_acc_narrow(
        circ, r2, t_reg[t_drop_r2:], r1[:w2] + [bg1], prod_buf, carries,
        shift_right=rem - t_drop_r2, subtract=False,
    )
    circ.x(bg1)  # restored cleanly to |0>!

    # 3'. HMR Measurement-Based QROM Uncomputation
    circ.hmr_qrom_uncompute(addr, [y[:w0], r1, r2], [c0, c1_mag, c2], hi_bits=len(addr) // 2)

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
    x_test = np.concatenate([edges, rng.integers(1, MAX_X + 1, size=20000, dtype=np.uint64)])

    for k_p, cf, drop, tdr2 in [
        (6, 28, 0, 0),
        (7, 28, 2, 0),
        (7, 28, 2, 3),
        (8, 28, 2, 0),
        (8, 28, 2, 3),
    ]:
        circ = build_v13_borrow_guard(k_prefix=k_p, c_frac=cf, drop_phase_lsbs=drop, t_drop_r2=tdr2)
        ph, x_ok, anc_ok = circ.simulate_batch(x_test, n_x_bits=22, seed=42)
        sc = circ.score_invsqrt(x_test, ph)
        ratio = REF_INVSQRT / sc["Q_times_C"] if sc["passed"] else 0.0
        print(
            f"v13 k={k_p} cf={cf} drop={drop} tdr2={tdr2} | x_ok={x_ok} anc_ok={anc_ok} PASS={str(sc['passed']):5s} "
            f"err=2^{sc['max_rel_log2']:6.2f} | Q={sc['Q']:3d} T={sc['toffolis']:4d} "
            f"C={sc['C_equiv']:7.1f} Q*C={sc['Q_times_C']:9,.0f} ({ratio:5.2f}x ref)"
        )
