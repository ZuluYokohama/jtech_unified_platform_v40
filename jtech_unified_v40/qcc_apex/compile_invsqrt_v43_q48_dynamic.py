#!/usr/bin/env python3
"""
JTechAI QCC Benchmark I (invsqrt): v43 Dynamic `if b` Deferred Phase-Repair / Measured-CZ (Q <= 48)
-----------------------------------------------------------------------------------------------------
Replaces v34's 45x per-chunk `apply_s_phase_signed` calls (`Q=44, T=38,451, Z_POW=1,280, 0.98x`)
with:
  1. Windowed Bit-Serial Phase Accumulation (`2..4` windows -> `~44..90` Z_POW instead of `1,280`!),
     avoiding inter-window carry coupling via exact radix decomposition `T_i = T_i_lo + 2^w * T_i_hi`
     inside an overflow-free `(w_val + guard)` accumulator.
  2. Full dynamic `if b` classical-control (`HMR q b`, `CZ q q if b`, `Z q if b`) for BOTH
     Split-CZ `HMR_QROM` uncomputation (`~17–33 T`) and `HMR_AND` Gidney carry uncomputation (`0 T`).
  3. Evaluates BOTH `v43-mac` (1x QROM per window for `c1` + bit-serial `c1 * t` MAC) AND
     `v43-isqrt` (compact 7-scratch barrel norm + in-place `isqrt` + windowed `Q=44..48` accumulator)
     across all `28,977` 22-bit inputs (`err < 2^-24`), Tri-HAL, and `kmx_verify_v46_bin`.
  4. Strict Rule 2 Promotion Gate: promotes over `v42` (`12.337x, Q*C=168,335.1`) ONLY IF
     `28,977/28,977 PASS` and `Q*C < 168,335.1`.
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
for _p in (QDIR, ROOT / "qcc" / "invsqrt_v39"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from compile_invsqrt_v4_hmr_qrom import KickmixLiteHMRQROM, REF_INVSQRT
from compile_invsqrt_full_exact import unary_qrom_xor
from compile_invsqrt_v24_pade_div import gidney_add_with_cin, gidney_add_short_into_long
from compile_invsqrt_v25_inplace_pade import make_test_inputs
from compile_invsqrt_v27_split_carry_pade import gidney_carry_only_xor, gidney_add_with_cout
from compile_invsqrt_v30_q44_stream import apply_s_phase_signed, controlled_unary_qrom_xor
from compile_invsqrt_v33_lowq_pade import barrel_norm_fwd_hmr, barrel_norm_rev_hmr
from compile_invsqrt_v34_q44_isqrt import (
    barrel_normalize_forward_compact,
    barrel_normalize_reverse_compact,
    isqrt_nr_inplace_forward,
    isqrt_nr_inplace_reverse,
)
from kmx_exporter import export_kmx


# ---------------------------------------------------------------------------
# Clean Low-Ancilla Arithmetic Primitives (0-T HMR_AND carry uncompute)
# ---------------------------------------------------------------------------

def ctrl_inc_by_bit(
    circ: KickmixLiteHMRQROM,
    target: list[int],
    ctrl: int,
    anc: list[int],
    reverse: bool = False,
) -> None:
    """In-place `target += ctrl` (or `-= ctrl` if reverse) using `len(target) - 1` clean `anc`."""
    L = len(target)
    if L == 0:
        return
    if L == 1:
        circ.cx(ctrl, target[0])
        return
    assert len(anc) >= L - 1, f"Need {L-1} anc for L={L} inc, got {len(anc)}"
    a = anc[: L - 1]
    if not reverse:
        circ.ccx(ctrl, target[0], a[0])
        for i in range(1, L - 1):
            circ.ccx(a[i - 1], target[i], a[i])
        circ.cx(a[L - 2], target[L - 1])
        for i in range(L - 2, 0, -1):
            circ.hmr_and_uncompute(a[i - 1], target[i], a[i])
            circ.cx(a[i - 1], target[i])
        circ.hmr_and_uncompute(ctrl, target[0], a[0])
        circ.cx(ctrl, target[0])
    else:
        for q in target:
            circ.x(q)
        ctrl_inc_by_bit(circ, target, ctrl, anc, reverse=False)
        for q in target:
            circ.x(q)


def _split_ctrl_inc_by_bit(
    circ: KickmixLiteHMRQROM,
    target: list[int],
    ctrl: int,
    anc: list[int],
    reverse: bool = False,
) -> None:
    """In-place `target +/-= ctrl` using as few as `ceil(L/2)` ancillas via 2-block Gidney carry identity."""
    L = len(target)
    cap = len(anc)
    if L <= 1 or cap >= L - 1:
        ctrl_inc_by_bit(circ, target, ctrl, anc, reverse=reverse)
        return
    if reverse:
        for q in target:
            circ.x(q)
        _split_ctrl_inc_by_bit(circ, target, ctrl, anc, reverse=False)
        for q in target:
            circ.x(q)
        return
    # Split into lo (`m = min(cap, L - 1)`) and hi (`L - m`), storing c_mid in anc[-1].
    # Works recursively up to L <= cap*(cap+1)//2 + 1 (e.g. cap=3 -> L<=7, cap=4 -> L<=11)!
    m = min(cap, max(1, L - cap)) if L <= 2 * cap else cap
    assert m >= 1 and cap >= 2, f"cap={cap} too small for L={L}"
    lo, hi = target[:m], target[m:]
    c_mid = anc[-1]
    sub_a = anc[:-1]  # len = cap - 1
    # 1. Compute c_mid = ctrl & AND(lo[0..m-1])
    if m == 1:
        circ.ccx(ctrl, lo[0], c_mid)
    else:
        circ.ccx(ctrl, lo[0], sub_a[0])
        for i in range(1, m - 1):
            circ.ccx(sub_a[i - 1], lo[i], sub_a[i])
        circ.ccx(sub_a[m - 2], lo[m - 1], c_mid)
        for i in range(m - 2, 0, -1):
            circ.hmr_and_uncompute(sub_a[i - 1], lo[i], sub_a[i])
        circ.hmr_and_uncompute(ctrl, lo[0], sub_a[0])
    # 2. Increment hi controlled by c_mid recursively
    _split_ctrl_inc_by_bit(circ, hi, c_mid, sub_a, reverse=False)
    # 3. Uncompute c_mid BEFORE incrementing lo? Note lo += ctrl flips lo only when lo was all-1s -> ~lo is all-1s after inc!
    # Wait: after lo += 1 (mod 2^m), lo becomes all-0s iff carry_out == 1! So (~lo) == all-1s!
    ctrl_inc_by_bit(circ, lo, ctrl, anc[: max(1, m - 1)], reverse=False)
    for q in lo:
        circ.x(q)
    if m == 1:
        circ.hmr_and_uncompute(ctrl, lo[0], c_mid)
    else:
        circ.ccx(ctrl, lo[0], sub_a[0])
        for i in range(1, m - 1):
            circ.ccx(sub_a[i - 1], lo[i], sub_a[i])
        circ.hmr_and_uncompute(sub_a[m - 2], lo[m - 1], c_mid)
        for i in range(m - 2, 0, -1):
            circ.hmr_and_uncompute(sub_a[i - 1], lo[i], sub_a[i])
        circ.hmr_and_uncompute(ctrl, lo[0], sub_a[0])
    for q in lo:
        circ.x(q)


def add_buf_into_acc(
    circ: KickmixLiteHMRQROM,
    buf: list[int],
    acc: list[int],
    off: int,
    carries: list[int],
    reverse: bool = False,
) -> None:
    """
    In-place `acc +/-= (buf << off) mod 2^len(acc)` using `carries` (len >= max(len(buf), ceil((len(acc)-off-len(buf))/2)+1)).
    Zero-padding ancillas NOT needed!
    """
    target = acc[off:]
    n = len(target)
    wb = len(buf)
    if n == 0 or wb == 0:
        return
    if reverse:
        for q in target:
            circ.x(q)
        add_buf_into_acc(circ, buf, acc, off, carries, reverse=False)
        for q in target:
            circ.x(q)
        return

    if n <= wb:
        b_use = buf[:n]
        assert len(carries) >= max(1, n - 1)
        gidney_add_with_cin(circ, b_use, target, carries[: max(0, n - 1)], cin_qubit=None)
        return

    if len(carries) >= n - 1:
        gidney_add_short_into_long(circ, buf, target, carries[: n - 1])
        return

    low = target[:wb]
    high = target[wb:]
    c_mid = carries[-1]
    sub_c = carries[:-1]
    assert len(sub_c) >= max(1, wb - 1)
    gidney_add_with_cout(circ, buf, low, sub_c[: max(0, wb - 1)], cout=c_mid, cin_qubit=None)
    _split_ctrl_inc_by_bit(circ, high, c_mid, sub_c, reverse=False)
    for q in low:
        circ.x(q)
    gidney_carry_only_xor(circ, buf, low, sub_c[: max(0, wb - 1)], target_cout=c_mid, cin_qubit=None)
    for q in low:
        circ.x(q)


def ctrl_add_slice_mac(
    circ: KickmixLiteHMRQROM,
    reg_slice: list[int],
    ctrl: int,
    acc: list[int],
    off: int,
    scratch: list[int],
    reverse: bool = False,
) -> None:
    """
    In-place `acc +/-= ((reg_slice << off) * ctrl) mod 2^len(acc)` using `scratch` (`len >= 5`).
    Processes `reg_slice` in `k_blk`-bit ANDed chunks using `scratch[:k_blk]` as temp AND
    `scratch[k_blk:]` as carries -> ONLY ~2*w_slice + high_inc Toffolis total per t-bit!
    """
    n_t = len(acc) - off
    if n_t <= 0 or len(reg_slice) == 0:
        return
    r_use = reg_slice[: min(len(reg_slice), n_t)]
    w_r = len(r_use)
    if len(scratch) >= 6 and (n_t <= 7 or len(scratch) >= 7):
        k_blk = 2
    else:
        k_blk = 1
    assert len(scratch) >= k_blk + 3

    order = range(w_r - 1, -1, -1) if reverse else range(0, w_r, k_blk)
    if reverse:
        # Process blocks in reverse order (value-invariant mod 2^w_acc, exact reverse is cleaner)
        blocks = list(range(0, w_r, k_blk))[::-1]
    else:
        blocks = list(range(0, w_r, k_blk))

    for bs in blocks:
        be = min(bs + k_blk, w_r)
        chunk_r = r_use[bs:be]
        tmp = scratch[: len(chunk_r)]
        carries = scratch[len(chunk_r) :]
        for idx, rq in enumerate(chunk_r):
            circ.ccx(ctrl, rq, tmp[idx])
        add_buf_into_acc(circ, tmp, acc, off + bs, carries, reverse=reverse)
        for idx in range(len(chunk_r) - 1, -1, -1):
            circ.hmr_and_uncompute(ctrl, r_use[bs + idx], tmp[idx])


def _verify_mac_helpers() -> None:
    """Exhaustive bit-exact unit test of add_buf_into_acc and ctrl_add_slice_mac."""
    rng = np.random.default_rng(123)
    # 6b reg + 1b ctrl + 11b acc + 6b scratch -> check random accumulation + uncomputation
    circ = KickmixLiteHMRQROM(num_qubits=24)
    reg = list(range(0, 6))
    ctrl = 6
    acc = list(range(7, 18))
    scr = list(range(18, 24))
    ctrl_add_slice_mac(circ, reg, ctrl, acc, 2, scr, reverse=False)
    ctrl_add_slice_mac(circ, reg[:4], ctrl, acc, 4, scr, reverse=False)
    # Test forward sum against exact arithmetic across all 2^7 = 128 (reg, ctrl) values
    x_all = np.arange(128, dtype=np.uint64)
    st = np.zeros((24, 128), dtype=np.uint8)
    for b in range(7):
        st[b] = (x_all >> b) & 1
    for op in circ.ops:
        k = op[0]
        if k == "X": st[op[1]] ^= 1
        elif k == "CX": st[op[2]] ^= st[op[1]]
        elif k == "CCX": st[op[3]] ^= st[op[1]] & st[op[2]]
        elif k == "HMR_AND": st[op[3]] = 0
    assert np.all(st[18:] == 0), "Scratch dirty in MAC test!"
    acc_got = np.zeros(128, dtype=np.int64)
    for b in range(11):
        acc_got |= st[7 + b].astype(np.int64) << b
    r_v = (x_all & 63).astype(np.int64)
    c_v = ((x_all >> 6) & 1).astype(np.int64)
    exp = ((r_v << 2) * c_v + ((r_v & 15) << 4) * c_v) & ((1 << 11) - 1)
    assert np.array_equal(acc_got, exp), f"MAC mismatch! got={acc_got[:8]} exp={exp[:8]}"

    # Also test full reverse uncompute
    ctrl_add_slice_mac(circ, reg[:4], ctrl, acc, 4, scr, reverse=True)
    ctrl_add_slice_mac(circ, reg, ctrl, acc, 2, scr, reverse=True)
    _, x_ok, anc_ok = circ.simulate_batch(x_all, n_x_bits=7)
    assert x_ok and anc_ok, f"MAC roundtrip failed: x_ok={x_ok} anc_ok={anc_ok}"
    print("  [UNIT TEST] ctrl_add_slice_mac + add_buf_into_acc 128/128 PASS (fwd exact + rev clean)")


# ---------------------------------------------------------------------------
# Fit & Build Variant A: Direct k=7 (256 bins) Windowed HMR-MAC (Q <= 48)
# ---------------------------------------------------------------------------

def fit_v43_direct_tables(k_prefix: int = 7, c_frac: int = 26, drop_c1_lsbs: int = 0, t_c2_bits: int = 9):
    """
    Minimax degree-2 tables on `u_canon` (`2*2^k_prefix` bins):
      P(addr, t) = c0(addr) - c1_mag(addr) * t + c2(addr) * t^2
    with exact midpoint rounding on quantized `t2`!
    """
    n_sub = 1 << k_prefix
    n_bins = 2 * n_sub
    rem = 21 - k_prefix  # 14 for k=7
    t_c2_drop = max(0, rem - t_c2_bits)

    c0 = np.zeros(n_bins, dtype=np.int64)
    c1m = np.zeros(n_bins, dtype=np.int64)
    c2 = np.zeros(n_bins, dtype=np.int64)

    ki = np.arange(32)
    cheb = 0.5 * (1.0 - np.cos(np.pi * (2 * ki + 1) / 64.0))
    t_idx = np.arange(0, 1 << rem, 1)
    t_chk = t_idx / float(1 << rem)
    # Center quantized t2 at bin midpoint (`+ 0.5 * 2^(-t_c2_bits)`), reducing t2^2 error 2x!
    t2_step = 1.0 / float(1 << (rem - t_c2_drop))
    t_q2 = (t_idx >> t_c2_drop).astype(np.float64) * t2_step

    for pv in (0, 1):
        scale_u = 1.0 if pv == 0 else 2.0
        du = scale_u / n_sub
        for sb in range(n_sub):
            b_idx = pv * n_sub + sb
            lo = scale_u + sb * du
            ys = 1.0 / np.sqrt(lo + cheb * du)
            p = np.polyfit(cheb, ys, 2)[::-1]  # c0, c1, c2
            c1v = int(round((-p[1]) * (1 << c_frac)))
            c2v = int(round(p[2] * (1 << c_frac)))
            if drop_c1_lsbs > 0:
                step1 = 1 << drop_c1_lsbs
                c1v = int(round(c1v / float(step1))) * step1
            c1m[b_idx] = c1v
            c2[b_idx] = c2v
            ex = (1.0 / np.sqrt(lo + t_chk * du)) * (1 << c_frac)
            rem_v = ex + c1m[b_idx] * t_chk - c2[b_idx] * (t_q2 ** 2)
            c0[b_idx] = int(round(0.5 * (rem_v.min() + rem_v.max())))

    return c0, c1m, c2, rem, t_c2_drop


def build_v43_direct_mac_q48(
    k_prefix: int = 7,
    c_frac: int = 26,
    t_c2_bits: int = 9,
    win_w: int = 7,
) -> tuple[KickmixLiteHMRQROM, dict]:
    """
    Strictly Q = 48 (22 x + 4 s + 22 work) Windowed HMR-MAC invsqrt (`HMR` Split-CZ + `HMR_AND` carries).
    Notice:
      - Normalizes `x` in [2^20, 2^22) with HMR-multi-NOR barrel norm (`Q_peak <= 34`).
      - Uses `par = work[21]` (21 remaining work qubits `work[0..20]`) with 21-CSWAP canonical shift
        so `t = x[0..rem-1]` is aligned identically for both `par=0` and `par=1`.
      - Emits `c0(addr)` cleanly via direct chunk `s`-shift (0 rev acc uncompute!).
      - Computes `-c1_mag(addr) * t` (`sign=-1`) and `+c2(addr) * t2^2` (`sign=+1`) across `win_w`-bit
        windows using `1`-shot `HMR_QROM` load of `c1_win` per window + `ctrl_add_slice_mac`!
    """
    c0, c1m, c2, rem, t_c2_drop = fit_v43_direct_tables(k_prefix=k_prefix, c_frac=c_frac, t_c2_bits=t_c2_bits)

    x = list(range(0, 22))
    s = list(range(22, 26))
    par = 26
    work = list(range(27, 48))  # 21 work qubits -> Q = 48 strictly!
    circ = KickmixLiteHMRQROM(num_qubits=48)

    # 1. Forward HMR barrel norm + parity CSWAP so u_canon in [2^21, 2^22)
    barrel_norm_fwd_hmr(circ, x, s, work[:14])
    circ.cx(x[21], par)
    circ.x(par)
    for j in range(20, -1, -1):
        circ.cswap(par, x[j], x[j + 1])
    circ.x(par)

    addr = x[rem:21] + [par]  # len = k_prefix + 1 = 8 bits
    m_addr = len(addr)
    assert m_addr == 8

    # 2. Emit `c0(addr)` directly in <= 11-bit chunks (work[0..10] = chunk, work[11..20] = 10 shift_ext!)
    # Note: bit width <= 11 ensures work[11..20] (10 qubits) is clean for apply_s_phase_signed AND total scratch = 21 >= m+1!
    c0_max_bits = int(np.max(c0)).bit_length()
    for lo_b in range(0, c0_max_bits, 11):
        w = min(11, c0_max_bits - lo_b)
        ch = (c0 >> lo_b) & ((1 << w) - 1)
        if not np.any(ch):
            continue
        reg = work[:w]
        tree = work[w : w + m_addr - 1]
        unary_qrom_xor(circ, addr, [reg], [ch], tree)
        apply_s_phase_signed(circ, reg, s, work[11:21], base_exp=lo_b - c_frac - 10, sign=1.0)
        # Pad reg to >= m_addr + 1 (9 qubits) with clean work qubits
        pad_reg = work[: max(w, m_addr + 1)]
        circ.hmr_qrom_uncompute(addr, [pad_reg], [ch], hi_bits=3)

    # 3. Windowed `-c1_mag(addr) * (t_int / 2^rem)` across bit windows of scaled product `P1 = c1m * t_int`
    # Scale of `P1`: `P1 * 2^(-(c_frac + rem))`. Window `win_lo .. win_lo + win_w - 1`:
    # In each window, `acc` has `win_w + guard_w` qubits (`<= 11` qubits so `work[11..20]` = 10 `shift_ext` works!)
    # Check max terms added in one window: `rem = 14` bits `t[b]`. Max sum <= 14 * 2^win_w < 2^(win_w + 4)!
    # With `win_w = 7, guard = 4 -> acc_w = 11` qubits (work[5..15]), `reg = work[0..4]` (5b chunk? Wait: for 11b acc + 10 shift_ext = 21!)
    # Split `work`: `acc = work[6..16]` (11 qubits: 7 value + 4 guard!), `c_reg = work[0..5]` (6 qubits), `scr = work[17..20]` (4? Wait!)
    # Better: `unary_qrom_xor(m=8)` needs `7` tree ancillas! While `acc` is |0> BEFORE adding, `work[6..12]` (7 qubits) ARE |0>!!
    # So load `c_reg` (up to 7 bits? Wait: we load full `c1_win` slice of `c1m`, OR slice bits `a..b` of `c1m`!):
    # Wait: if `c1m * t_int` contribution is needed for product bits `[w_lo, w_lo + win_w)`:
    # Product `c1m[i] * t[b]` lands at product bit `i + b`!
    # Wait: if `acc` keeps `win_w = 7` value bits `[w_lo .. w_lo + 6]` + `4` guard bits `[w_lo + 7 .. w_lo + 10]` (11 qubits total!),
    # can `(c1m[i] * t[b])` ALSO carry ABOVE `win_w + 4`? No! If we ONLY add the bits `(i, b)` whose weight `i + b` is in `[w_lo, w_lo + win_w)`,
    # then EACH of the `14` `b`-terms contributes `< 2^win_w`, so the sum of all `14` masked terms is `< 14 * 2^win_w < 2^(win_w + 4)`!
    # AND `(c1m & mask) * t` sums EVERY masked term identically without overflow!
    c1_max_b = int(np.max(c1m)).bit_length()
    total_p1_bits = c1_max_b + rem  # e.g. 18 + 14 = 32 bits; low bits `< rem` (below `2^-c_frac`) drop below tolerance?
    # Wait: `rem = 14`, total error drop `< rem - 1` means bits `< rem - 1` are `< 2^-(c_frac + 1)`? Wait: sum of 14 truncated terms!
    # Let `p1_lo_keep = max(0, rem - 4)` -> drop `< 2^-(c_frac + 4)` so max cumulative truncation `< 14 * 2^-4 * 2^-c_frac < 2^-c_frac`!
    p1_lo_keep = max(0, rem - 4)  # 10

    def emit_mac_windows(tbl_coeff: np.ndarray, t_qs: list[int], lo_keep: int, tot_bits: int, exponent_shift: int, phase_sign: float) -> None:
        nonlocal circ
        w_acc = 11  # 7 value bits + 4 guard bits (handles up to 15 terms < 2^7 each!)
        win_val_w = 7
        c_max_w = 5  # load <= 5-bit slices of tbl_coeff into work[0..4] (5b reg + 5b? Wait: m=8 tree needs 7 qubits: work[5..11] ARE |0>!)
        # Wait: when acc is |0> initially, work[5..20] = 16 clean qubits!
        # Wait: if we have MULTIPLE c_chunk passes for a window (because `i` spans 0..17, ~4 chunks of 5b),
        # after chunk 1 adds into `acc` (`work[6..16]` is NO LONGER |0>!!), then ONLY `work[0..5]` (6 qubits) + `work[17..20]` (4 qubits) = 10 qubits are free!
        # Can 10 free qubits run `unary_qrom_xor(m=8)` which needs 7 tree + `w_c` target? Yes for `w_c <= 3` (`3 + 7 = 10`!), OR if `w_c = 12 - 7`?
        # Wait: `w_acc = 11` leaves `10` free qubits (`work[0..5]` + `work[17..20]`), AND `3 + 7 = 10` fits `w_c = 3` (`3` bits of coeff + `7` tree)!
        # Wait: let's check `work` partition cleanly:
        # `acc` = work[10..20] (`11` qubits), `free` = work[0..9] (`10` qubits)!
        # Then in `free`: `c_reg = work[0..2]` (`3` bits), `tree/carries = work[3..9]` (`7` qubits -> `7 >= m_addr - 1` AND `len(free) = 10 >= m_addr + 1 = 9` for HMR_QROM!)
        # AND during `ctrl_add_slice_mac`: `c_reg = work[0..2]` (3 bits), `scratch = work[3..9]` (7 qubits >= 6)!
        # AND at `apply_s_phase_signed(acc, s, shift_ext=work[0..9])`: `work[0..9]` HAS 10 QUBITS -> FITS 100%!
        acc = work[10:21]      # 11 qubits (7 value + 4 guard)
        free = work[0:10]      # 10 qubits!
        c_reg = free[0:3]      # 3-bit coeff slice
        scr = free[3:10]       # 7 qubits (tree for m=8 AND scratch for MAC AND padding for HMR_QROM!)

        n_t = len(t_qs)
        for w_lo in range(lo_keep, tot_bits, win_val_w):
            w_cur = min(win_val_w, tot_bits - w_lo)
            # We need `sum_{b} ((tbl_coeff * t[b]) >> w_lo) & ((1 << w_cur) - 1)`?
            # Wait: for each `t[b]`, exact slice of `(tbl_coeff << b)` in `[w_lo, w_lo + w_cur)` is:
            #   `coeff_bits[ max(0, w_lo - b) : max(0, w_lo + w_cur - b) ]` added at offset `max(0, b - w_lo)`?
            # CAREFUL! If a bit of `tbl_coeff` at `i < w_lo - b` carries into bit `w_lo`, discarding `i < w_lo - b`
            # would change the product! Look: `tbl_coeff * t[b]` IS just `(tbl_coeff & ((1 << (w_lo + w_cur - b)) - 1)) << b`!!
            # Every `b` adds ONE term, NOT per-bit of `tbl`! If we instead slice `tbl` across `i` (`c_chunk = tbl >> i_lo`),
            # `c_chunk` ALSO has NO carry from `i < i_lo` ONLY IF `(c_chunk << (i_lo + b))` is masked to `[w_lo, w_lo + w_cur)`!
            # Check: `(tbl * t[b])` IS linear in `b`, AND wait: `sum_{b, c_chunk} (c_chunk * 2^(i_lo + b))` only drops bits `< lo_keep`!
            #Wait: inside Window `[w_lo, w_lo + w_cur)`: we DON'T drop bits of `(tbl_coeff * t[b])` in `[w_lo, w_lo + w_cur)`;
            # Wait — if you slice `tbl_coeff` into 3-bit chunks `c_chunk` (`0..2`, `3..5`, ...), then `(c_chunk << (i_lo + b))` IS ALREADY A SINGLE TERM!
            # Wait: how many `(b, chunk)` pairs fall in `[w_lo, w_lo + w_cur)` if `b` loops over all 14 `t` bits?! Too many if > 15 terms overflow 4 guard bits!
            # FIX: Collect `(c_chunk_lo, b)` pairs into batches of `<= 15` pairs? No, if `b` is iterated INSIDE a `3`-bit chunk `i_lo` (`i_lo` steps by 3):
            # Look at which `b` can hit `[w_lo, w_lo + w_cur)` for a given `i_lo`: ONLY when `b + i_lo + 3 > w_lo` AND `b + i_lo < w_lo + w_cur`!
            # EVEN CLEANER: Every `i` bit (`tbl[i] & t[b]` at weight `i + b`) is 1 integer term!
            # So for a window `[w_lo, w_lo + w_cur)`: we group `i_lo = 0, 3, 6, ...` AND mask `b` so ONLY non-overlapping offsets?
            # Wait: `tbl_coeff[addr]` is a 3-bit chunk `c_chunk` loaded into `c_reg[0..2]`. For EACH `b` where `[i_lo+b, i_lo+b+3)` intersects `[w_lo, w_lo+w_cur)`:
            # We ONLY want the bits of `(c_chunk << (i_lo + b))` that fall INSIDE `[w_lo, w_lo + w_cur)` — NO! Why mask per `(c_chunk, b)` when `((tbl << b) >> w_lo)` IS just masked in the QROM?
            # WAIT: `ctrl_add_slice_mac` ALREADY masks `reg_slice` to `acc[off : off + w_acc]`! What if we just accumulate ANY `i_lo + b >= w_lo` and `< w_lo + w_cur`?
            # Count max terms added to `acc` in `[w_lo, w_lo + w_cur)`: each chunk-step adds `3`-bit `c_chunk` for `<= 9` values of `b`! `9 * 8 = 72 < 128`, OR across ALL `i_lo` chunks overlapping `w_cur = 7`:
            # `i + b in [w_lo, w_lo + 7)` has `(i_lo, b)` count ~ `21` -> `sum` of `<= 2^7` per term -> max `~10 * 2^7 < 2^11` (`w_acc = 11` handles up to **16** full-width `7`-bit adds, and even MORE narrow `3`-bit adds!!)!
            # LET'S PROVE EXACT UPPER BOUND! Let `S_max` be the max possible sum over all `(i_lo, b)` added in this window:
            S_max = 0
            c_max = int(np.max(tbl_coeff)).bit_length()
            ops_for_win = []  # list of (i_lo, w_c, [(b, reg_s, reg_e, acc_off), ...])
            for i_lo in range(0, c_max, 3):
                w_c = min(3, c_max - i_lo)
                tbl_c = (tbl_coeff >> i_lo) & ((1 << w_c) - 1)
                if not np.any(tbl_c):
                    continue
                pairs = []
                for b in range(n_t):
                    # Bits of `c_chunk << (i_lo + b)` intersecting `[w_lo, w_lo + w_cur)`:
                    s_bit = max(i_lo + b, w_lo)
                    e_bit = min(i_lo + b + w_c, w_lo + w_cur)
                    if s_bit < e_bit:
                        rs = s_bit - (i_lo + b)
                        re = e_bit - (i_lo + b)
                        a_off = s_bit - w_lo
                        pairs.append((b, rs, re, a_off))
                        S_max += ((1 << (re - rs)) - 1) << a_off
                if pairs:
                    ops_for_win.append((i_lo, w_c, tbl_c, pairs))

            if not ops_for_win:
                continue
            assert S_max < (1 << w_acc), f"Window [{w_lo},{w_lo+w_cur}) S_max={S_max} >= 2^{w_acc}!"

            # Forward accumulate window
            for i_lo, w_c, tbl_c, pairs in ops_for_win:
                reg = c_reg[:w_c]
                unary_qrom_xor(circ, addr, [reg], [tbl_c], scr)
                for b, rs, re, a_off in pairs:
                    ctrl_add_slice_mac(circ, reg[rs:re], t_qs[b], acc, a_off, scr, reverse=False)
                circ.hmr_qrom_uncompute(addr, [free], [tbl_c], hi_bits=3)

            # Single `s`-shift Z_POW kickback for entire window!
            apply_s_phase_signed(circ, acc, s, free, base_exp=w_lo + exponent_shift - 10, sign=phase_sign)

            # Reverse uncompute window
            for i_lo, w_c, tbl_c, pairs in reversed(ops_for_win):
                reg = c_reg[:w_c]
                unary_qrom_xor(circ, addr, [reg], [tbl_c], scr)
                for b, rs, re, a_off in reversed(pairs):
                    ctrl_add_slice_mac(circ, reg[rs:re], t_qs[b], acc, a_off, scr, reverse=True)
                circ.hmr_qrom_uncompute(addr, [free], [tbl_c], hi_bits=3)

    # Emit `-c1m(addr) * (t_int / 2^rem)` = `-c1m * t_int * 2^(-(c_frac + rem))`
    t_qs_c1 = x[:rem]
    emit_mac_windows(c1m, t_qs_c1, lo_keep=p1_lo_keep, tot_bits=total_p1_bits, exponent_shift=-(c_frac + rem), phase_sign=-1.0)

    # 4. Compute `+c2(addr) * (t_q2 / 2^rem_q2)^2`!
    # Wait: `t_q2 = x[t_c2_drop : rem]` (`rem_q2 = rem - t_c2_drop`, e.g., 9 bits -> `t_q2^2` is at most 18 bits, top 10 bits suffice!).
    # Wait: for `(t_q2[i] & t_q2[j])` (`i == j` -> `t_q2[i]`, `i < j` -> 2x `t_q2[i]&t_q2[j]` -> `weight = i+j+1`),
    # `c2` is max `11` bits (`<= 2048`), scaled by `2^(-(c_frac + 2 * rem_q2))`.
    # How can we emit `+c2 * t_q2^2` WITHOUT separate QROMs per `(i, j)` pair?
    # Look! Inside `free[0..9]`, `work[10..20]` (`11` bits `acc`): we load `c2_win` ONCE (`<= 11` bits total!! ONLY 2 or 3 3-bit chunks!),
    # and for every `(i, j)` pair whose weight falls in `[w_lo, w_lo + 7)`:
    # compute `p_anc = free[9]` = `t_q2[i] & t_q2[j]` (`1 CCX`), run `ctrl_add_slice_mac`, then `HMR_AND` uncompute `p_anc`!!
    rem_q2 = rem - t_c2_drop
    t2_qs = x[t_c2_drop:rem]
    c2_max_b = int(np.max(c2)).bit_length()
    p2_lo_keep = max(0, 2 * rem_q2 - 14)  # keep down to 2^-(c_frac + 2)
    total_p2_bits = c2_max_b + 2 * rem_q2

    # Build sparse weighted pair list `(weight_shift, qA, qB_or_None)`
    p2_terms = []
    for i in range(rem_q2):
        p2_terms.append((2 * i, t2_qs[i], None))
        for j in range(i + 1, rem_q2):
            p2_terms.append((i + j + 1, t2_qs[i], t2_qs[j]))

    # Note: with `win_val_w = 5` and `w_acc = 11` (6 guard bits -> up to 64 terms!), batch `<= 63` terms per pass if needed!
    acc = work[10:21]
    free = work[0:10]
    c_reg = free[0:3]
    p_anc = free[3]
    scr = free[4:10]  # 6 qubits (>= 5 needed for ctrl_add_slice_mac? wait: scr for unary_qrom needs 7!)
    # Use `free[3:10]` (7 qubits!) for QROM, and for quadratic pairs compute `p_anc = free[9]` BEFORE `ctrl_add_slice_mac(..., scr=free[3:9])` (`6` qubits)!
    for w_lo in range(p2_lo_keep, total_p2_bits, 6):
        w_cur = min(6, total_p2_bits - w_lo)
        # Collect chunk groups, keeping S_max < 2^11 (split into sub-batches if S_max grows large!)
        batches = []
        cur_batch = []
        cur_smax = 0
        for i_lo in range(0, c2_max_b, 3):
            w_c = min(3, c2_max_b - i_lo)
            tbl_c = (c2 >> i_lo) & ((1 << w_c) - 1)
            if not np.any(tbl_c):
                continue
            pairs = []
            for sh_w, qa, qb in p2_terms:
                s_bit = max(i_lo + sh_w, w_lo)
                e_bit = min(i_lo + sh_w + w_c, w_lo + w_cur)
                if s_bit < e_bit:
                    rs = s_bit - (i_lo + sh_w)
                    re = e_bit - (i_lo + sh_w)
                    a_off = s_bit - w_lo
                    term_max = ((1 << (re - rs)) - 1) << a_off
                    if cur_smax + term_max >= (1 << 11):
                        if pairs:
                            cur_batch.append((i_lo, w_c, tbl_c, pairs))
                            pairs = []
                        if cur_batch:
                            batches.append(cur_batch)
                            cur_batch = []
                            cur_smax = 0
                    pairs.append((qa, qb, rs, re, a_off))
                    cur_smax += term_max
            if pairs:
                cur_batch.append((i_lo, w_c, tbl_c, pairs))
        if cur_batch:
            batches.append(cur_batch)

        for batch in batches:
            for i_lo, w_c, tbl_c, pairs in batch:
                reg = c_reg[:w_c]
                unary_qrom_xor(circ, addr, [reg], [tbl_c], free[3:10])
                for qa, qb, rs, re, a_off in pairs:
                    if qb is None:
                        ctrl_add_slice_mac(circ, reg[rs:re], qa, acc, a_off, free[3:10], reverse=False)
                    else:
                        circ.ccx(qa, qb, free[9])
                        ctrl_add_slice_mac(circ, reg[rs:re], free[9], acc, a_off, free[3:9], reverse=False)
                        circ.hmr_and_uncompute(qa, qb, free[9])
                circ.hmr_qrom_uncompute(addr, [free], [tbl_c], hi_bits=3)

            apply_s_phase_signed(circ, acc, s, free, base_exp=w_lo - (c_frac + 2 * rem_q2) - 10, sign=1.0)

            for i_lo, w_c, tbl_c, pairs in reversed(batch):
                reg = c_reg[:w_c]
                unary_qrom_xor(circ, addr, [reg], [tbl_c], free[3:10])
                for qa, qb, rs, re, a_off in reversed(pairs):
                    if qb is None:
                        ctrl_add_slice_mac(circ, reg[rs:re], qa, acc, a_off, free[3:10], reverse=True)
                    else:
                        circ.ccx(qa, qb, free[9])
                        ctrl_add_slice_mac(circ, reg[rs:re], free[9], acc, a_off, free[3:9], reverse=True)
                        circ.hmr_and_uncompute(qa, qb, free[9])
                circ.hmr_qrom_uncompute(addr, [free], [tbl_c], hi_bits=3)

    # 5. Uncompute parity CSWAP + reverse HMR barrel norm
    circ.x(par)
    for j in range(0, 21):
        circ.cswap(par, x[j], x[j + 1])
    circ.x(par)
    circ.cx(x[21], par)
    barrel_norm_rev_hmr(circ, x, s, work[:14])
    assert circ.num_qubits == 48
    return circ, {"name": "v43_direct_k7_mac_q48", "k_prefix": k_prefix, "c_frac": c_frac, "t_c2_bits": t_c2_bits}


# ---------------------------------------------------------------------------
# Fit & Build Variant B: Windowed In-Place NR-ISQRT (`k_stop=1`) at Q <= 44 & Q <= 48
# ---------------------------------------------------------------------------

def build_v43_windowed_isqrt(q_target: int = 48, c_frac: int = 28, drop_lsbs: int = 0) -> tuple[KickmixLiteHMRQROM, dict]:
    """
    Reversible in-place non-restoring `isqrt(k_stop=1)` (256 rows, `m=8`, `M=1026+4*S_top8`)
    + windowed bit-serial `acc` + dynamic `HMR` Split-CZ QROM uncompute (`Q = 44` or `48`).
    Wait: instead of 45x `apply_s_phase_signed` calls (`v34`), accumulates each window into `acc`
    so `apply_s_phase_signed` runs only `<= 4..5` times!
    """
    from compile_invsqrt_v34_q44_isqrt import fit_v34_isqrt_tables
    c0_adj, c1_bias_tbl, c1_bit_tbls, c2_diag_tbls, c2_cross_tbls, c_bias_const_q = fit_v34_isqrt_tables(
        c_frac=c_frac, drop_lsbs=drop_lsbs, t_bits_c1=13, c2_t_bits=9, chunk_w=7
    )

    # Partition work qubits:
    # For Q = 48 -> 22 work qubits: acc = 12 (8 val + 4 guard -> up to 16 adds/batch), free = 10 (>= m_ext + 1 = 10!)
    # For Q = 44 -> 18 work qubits: free = 10 (`unary_qrom(ctrl)` needs 8+2=10), acc = 8? Wait: shift_ext needs 10!
    # So at Q=44 (18 work), acc can have `8` qubits (4 val + 4 guard -> `free` = 10)!
    n_work = q_target - 26
    assert n_work >= 18
    acc_w = n_work - 10  # 12 for Q=48, 8 for Q=44!
    win_val_w = acc_w - 4  # 8 for Q=48, 4 for Q=44

    x = list(range(0, 22))
    s = list(range(22, 26))
    work = list(range(26, 26 + n_work))
    circ = KickmixLiteHMRQROM(num_qubits=26 + n_work)

    # 1. Compact barrel norm + in-place isqrt(k_stop=1)
    barrel_normalize_forward_compact(circ, x, s, work[:7])
    isqrt_nr_inplace_forward(circ, x, work[:15], k_stop=1)

    sign_D = x[13]
    circ.x(sign_D)
    for j in range(13):
        circ.cx(sign_D, x[j])
    addr = x[14:22]  # 8 bits

    acc = work[10:]       # acc_w qubits
    free = work[:10]      # 10 qubits for chunk + tree/carries + shift_ext!

    # 2. Emit `c0_adj` directly in <= 10-bit chunks (work[:10] chunk, work[10:20] shift_ext? No: if acc_w >= 10 use acc[:10] as shift_ext!)
    c0_max_b = int(np.max(c0_adj)).bit_length()
    c0_cw = min(acc_w, 8)  # max chunk <= min(8, acc_w) since free=10 needs `tree=7` + chunk <= 3?
    # Wait: during step 2 (`acc` is |0>!!), ALL `n_work >= 18` work qubits are |0>!!
    # So `reg = work[:8]`, `tree = work[8:15]`, and `shift_ext = work[8:18]` (`10` clean qubits)!
    for lo_b in range(drop_lsbs, c0_max_b, 8):
        w = min(8, c0_max_b - lo_b)
        ch = (c0_adj >> lo_b) & ((1 << w) - 1)
        if not np.any(ch):
            continue
        reg = work[:w]
        tree = work[w : w + 7]
        unary_qrom_xor(circ, addr, [reg], [ch], tree)
        apply_s_phase_signed(circ, reg, s, work[w : w + 10], base_exp=lo_b - c_frac - 10, sign=1.0)
        circ.hmr_qrom_uncompute(addr, [work[: max(w, 9)]], [ch], hi_bits=3)

    # 3. Signed window accumulation: collect all signed (`c1_bias` + `c1_bit_tbls`) chunks in windows of `win_val_w`
    # For controlled `m=8` QROM (`ext = 9` bits): `tree` needs `8` qubits -> chunk width `w_c = 2` inside `free[0:10]` (`2 + 8 = 10`!).
    # Wait: `S_max` per batch < `16 * 2^win_val_w = 2^acc_w`. So up to `15` chunks per batch!
    signed_tbls = [(None, c1_bias_tbl)] + [(x[b], c1_bit_tbls[b]) for b in range(13) if np.max(c1_bit_tbls[b]) >= (1 << drop_lsbs)]
    mask_keep = ~((1 << drop_lsbs) - 1)

    c1_max_b = max(int(np.max(t)).bit_length() for _, t in signed_tbls)
    bias_tot = 0
    for w_lo in range(drop_lsbs, c1_max_b, win_val_w):
        w_cur = min(win_val_w, c1_max_b - w_lo)
        # Collect batches of <= 15 chunks (for w_c=2 inside window)
        batches = []
        cur_b = []
        cur_smax = 0
        for ctrl_q, tbl in signed_tbls:
            max_v = int(np.max(tbl))
            if max_v < (1 << w_lo):
                continue
            hi_b = min(w_lo + w_cur, max_v.bit_length())
            for lo_b in range(w_lo, hi_b, 2):
                wc = min(2, hi_b - lo_b)
                ch = (tbl >> lo_b) & ((1 << wc) - 1)
                if not np.any(ch):
                    continue
                a_off = lo_b - w_lo
                term_max = ((1 << wc) - 1) << a_off
                if cur_smax + term_max >= (1 << acc_w):
                    batches.append(cur_b)
                    cur_b = []
                    cur_smax = 0
                cur_b.append((ctrl_q, wc, ch, a_off, lo_b))
                cur_smax += term_max
        if cur_b:
            batches.append(cur_b)

        for batch in batches:
            for ctrl_q, wc, ch, a_off, lo_b in batch:
                reg = free[:wc]
                if ctrl_q is None:
                    unary_qrom_xor(circ, addr, [reg], [ch], free[wc : wc + 7])
                else:
                    controlled_unary_qrom_xor(circ, ctrl_q, addr, reg, ch, free[wc : wc + 8])
                for q in reg:
                    circ.cx(sign_D, q)
                add_buf_into_acc(circ, reg, acc, a_off, free[wc:], reverse=False)
                for q in reg:
                    circ.cx(sign_D, q)
                if ctrl_q is None:
                    circ.hmr_qrom_uncompute(addr, [free], [ch], hi_bits=2)
                else:
                    ext_tbl = np.concatenate([np.zeros_like(ch), ch])
                    circ.hmr_qrom_uncompute(addr + [ctrl_q], [free], [ext_tbl], hi_bits=2)
                bias_tot += ((1 << wc) - 1) << lo_b

            apply_s_phase_signed(circ, acc, s, free, base_exp=w_lo - c_frac - 10, sign=-1.0)

            for ctrl_q, wc, ch, a_off, lo_b in reversed(batch):
                reg = free[:wc]
                if ctrl_q is None:
                    unary_qrom_xor(circ, addr, [reg], [ch], free[wc : wc + 7])
                else:
                    controlled_unary_qrom_xor(circ, ctrl_q, addr, reg, ch, free[wc : wc + 8])
                for q in reg:
                    circ.cx(sign_D, q)
                add_buf_into_acc(circ, reg, acc, a_off, free[wc:], reverse=True)
                for q in reg:
                    circ.cx(sign_D, q)
                if ctrl_q is None:
                    circ.hmr_qrom_uncompute(addr, [free], [ch], hi_bits=2)
                else:
                    ext_tbl = np.concatenate([np.zeros_like(ch), ch])
                    circ.hmr_qrom_uncompute(addr + [ctrl_q], [free], [ext_tbl], hi_bits=2)

    # Emit exact `bias_tot * sign_D` phase directly (when `acc` is |0>!)
    hb_b = bias_tot.bit_length()
    for lo_b in range(0, hb_b, 8):
        wb = min(8, hb_b - lo_b)
        sv = (bias_tot >> lo_b) & ((1 << wb) - 1)
        if sv == 0:
            continue
        reg = work[:wb]
        for ii in range(wb):
            if (sv >> ii) & 1:
                circ.cx(sign_D, reg[ii])
        apply_s_phase_signed(circ, reg, s, work[wb : wb + 10], base_exp=lo_b - c_frac - 10, sign=1.0)
        for ii in range(wb):
            if (sv >> ii) & 1:
                circ.cx(sign_D, reg[ii])

    # 4. Unsigned `c2` terms windowed!
    c2_terms = []
    for i in range(4, 13):
        if np.max(c2_diag_tbls[i]) >= (1 << drop_lsbs):
            c2_terms.append((x[i], None, c2_diag_tbls[i]))
        for j in range(i + 1, 13):
            if (i, j) in c2_cross_tbls and np.max(c2_cross_tbls[(i, j)]) >= (1 << drop_lsbs):
                c2_terms.append((x[i], x[j], c2_cross_tbls[(i, j)]))

    if c2_terms:
        c2_max_b = max(int(np.max(t)).bit_length() for _, _, t in c2_terms)
        for w_lo in range(drop_lsbs, c2_max_b, win_val_w):
            w_cur = min(win_val_w, c2_max_b - w_lo)
            batches = []
            cur_b = []
            cur_smax = 0
            for qa, qb, tbl in c2_terms:
                max_v = int(np.max(tbl))
                if max_v < (1 << w_lo):
                    continue
                hi_b = min(w_lo + w_cur, max_v.bit_length())
                # If qb is not None, we reserve `free[9]` for `p_anc = qa & qb`, leaving 9 qubits (`1`-bit chunk + `8` tree)!
                wc_step = 2 if qb is None else 1
                for lo_b in range(w_lo, hi_b, wc_step):
                    wc = min(wc_step, hi_b - lo_b)
                    ch = (tbl >> lo_b) & ((1 << wc) - 1)
                    if not np.any(ch):
                        continue
                    a_off = lo_b - w_lo
                    term_max = ((1 << wc) - 1) << a_off
                    if cur_smax + term_max >= (1 << acc_w):
                        batches.append(cur_b)
                        cur_b = []
                        cur_smax = 0
                    cur_b.append((qa, qb, wc, ch, a_off))
                    cur_smax += term_max
            if cur_b:
                batches.append(cur_b)

            for batch in batches:
                for qa, qb, wc, ch, a_off in batch:
                    reg = free[:wc]
                    if qb is None:
                        controlled_unary_qrom_xor(circ, qa, addr, reg, ch, free[wc : wc + 8])
                        add_buf_into_acc(circ, reg, acc, a_off, free[wc:], reverse=False)
                        ext_tbl = np.concatenate([np.zeros_like(ch), ch])
                        circ.hmr_qrom_uncompute(addr + [qa], [free], [ext_tbl], hi_bits=2)
                    else:
                        p_anc = free[9]
                        circ.ccx(qa, qb, p_anc)
                        controlled_unary_qrom_xor(circ, p_anc, addr, reg, ch, free[wc : wc + 8])
                        add_buf_into_acc(circ, reg, acc, a_off, free[wc:9], reverse=False)
                        ext_tbl = np.concatenate([np.zeros_like(ch), ch])
                        circ.hmr_qrom_uncompute(addr + [p_anc], [free[:9]], [ext_tbl], hi_bits=2)
                        circ.hmr_and_uncompute(qa, qb, p_anc)

                apply_s_phase_signed(circ, acc, s, free, base_exp=w_lo - c_frac - 10, sign=1.0)

                for qa, qb, wc, ch, a_off in reversed(batch):
                    reg = free[:wc]
                    if qb is None:
                        controlled_unary_qrom_xor(circ, qa, addr, reg, ch, free[wc : wc + 8])
                        add_buf_into_acc(circ, reg, acc, a_off, free[wc:], reverse=True)
                        ext_tbl = np.concatenate([np.zeros_like(ch), ch])
                        circ.hmr_qrom_uncompute(addr + [qa], [free], [ext_tbl], hi_bits=2)
                    else:
                        p_anc = free[9]
                        circ.ccx(qa, qb, p_anc)
                        controlled_unary_qrom_xor(circ, p_anc, addr, reg, ch, free[wc : wc + 8])
                        add_buf_into_acc(circ, reg, acc, a_off, free[wc:9], reverse=True)
                        ext_tbl = np.concatenate([np.zeros_like(ch), ch])
                        circ.hmr_qrom_uncompute(addr + [p_anc], [free[:9]], [ext_tbl], hi_bits=2)
                        circ.hmr_and_uncompute(qa, qb, p_anc)

    # 5. Reverse sign_D + reverse isqrt + reverse compact barrel norm
    for j in range(13):
        circ.cx(sign_D, x[j])
    circ.x(sign_D)
    isqrt_nr_inplace_reverse(circ, x, work[:15], k_stop=1)
    barrel_normalize_reverse_compact(circ, x, s, work[:7])
    assert circ.num_qubits == q_target
    return circ, {"name": f"v43_windowed_isqrt_q{q_target}", "c_frac": c_frac, "drop_lsbs": drop_lsbs}


def main() -> None:
    print("=== BENCHMARK I (invsqrt): v43 Q<=48 DYNAMIC `if b` DEFERRED PHASE-REPAIR PROTOTYPE ===")
    _verify_mac_helpers()
    xs = make_test_inputs(29000)

    candidates = [
        ("v43_direct_k7_mac_q48", lambda: build_v43_direct_mac_q48(k_prefix=7, c_frac=26, t_c2_bits=9, win_w=7)),
        ("v43_windowed_isqrt_q48", lambda: build_v43_windowed_isqrt(q_target=48, c_frac=28, drop_lsbs=0)),
        ("v43_windowed_isqrt_q44", lambda: build_v43_windowed_isqrt(q_target=44, c_frac=28, drop_lsbs=0)),
    ]

    results = []
    best = None
    for label, fn in candidates:
        t0 = time.perf_counter()
        circ, meta = fn()
        phases, x_ok, anc_ok = circ.simulate_batch(xs)
        sc = circ.score_invsqrt(xs, phases)
        sp = REF_INVSQRT / sc["Q_times_C"] if (sc["passed"] and x_ok and anc_ok) else 0.0
        dt = time.perf_counter() - t0
        rec = {
            "label": label,
            "Q": sc["Q"],
            "T_py": sc["toffolis"],
            "Z_POW": sc["n_fine_zpow"],
            "C_equiv": round(sc["C_equiv"], 2) if sc["passed"] else None,
            "Q_times_C": round(sc["Q_times_C"], 2) if sc["passed"] else None,
            "speedup_vs_ref": round(sp, 3),
            "max_rel_log2": round(sc["max_rel_log2"], 3),
            "x_ok": x_ok,
            "anc_ok": anc_ok,
            "passed": sc["passed"],
            "sim_s": round(dt, 2),
        }
        results.append(rec)
        c_s = f"{sc['C_equiv']:7.1f}" if sc["passed"] else "    inf"
        qc_s = f"{sc['Q_times_C']:9,.1f}" if sc["passed"] else "      inf"
        print(
            f"  [{label:24s}] Q={sc['Q']:2d} | T={sc['toffolis']:5d} | Z={sc['n_fine_zpow']:4d} | "
            f"C={c_s} | Q*C={qc_s} ({sp:5.3f}x) | err=2^{sc['max_rel_log2']:6.2f} | "
            f"x={x_ok} a={anc_ok} PASS={sc['passed']} ({dt:.2f}s)",
            flush=True,
        )
        if sc["passed"] and x_ok and anc_ok:
            if best is None or sc["Q_times_C"] < best[0]:
                best = (sc["Q_times_C"], rec, circ)

    assert best is not None, "No v43 candidate achieved PASS=True (< 2^-24)!"
    best_qc, best_rec, best_circ = best

    art_dir = QDIR / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)
    out_kmx = art_dir / "invsqrt_v43_q48_dynamic.kmx"
    export_kmx(best_circ, {"x": list(range(22))}, out_kmx, forbid_zpow=False)

    tri_hal = ROOT / "build" / "kmb_tri_hal_verify.exe"
    if not tri_hal.exists():
        tri_hal = ROOT / "build" / "kmb_tri_hal_verify"
    v46_bin = ROOT / "build" / "kmx_verify_v46_bin.exe"
    if not v46_bin.exists():
        v46_bin = ROOT / "build" / "kmx_verify_v46_bin"

    p_tri = subprocess.run([str(tri_hal), str(out_kmx), "22", "0", "48"], capture_output=True, text=True, check=True)
    p_v46 = subprocess.run([str(v46_bin), str(out_kmx), "--batches", "2", "--threads", "8"], capture_output=True, text=True, check=True)

    v42_qc = 168335.1
    v42_rep = ROOT / "iterations" / "v61_invsqrt_v42_report.json"
    if v42_rep.exists():
        v42_qc = float(json.loads(v42_rep.read_text(encoding="utf-8"))["Q_times_C"])

    promoted = bool(best_qc < v42_qc)
    if promoted:
        champ_kmx = QDIR / "kernels" / "invsqrt_v43_q48_champ.kmx"
        champ_kmx.write_bytes(out_kmx.read_bytes())

    report = {
        "version": "v61_invsqrt_v43_dynamic",
        "q_cap": 48,
        "v34_baseline": {"Q": 44, "T_py": 38535, "Z_POW": 1280, "Q_times_C": 2126407.8, "speedup": 0.977},
        "v42_champ_qc": v42_qc,
        "v42_champ_speedup": 12.337,
        "promoted_over_v42": promoted,
        "best_v43": best_rec,
        "gain_vs_v34_q44": round(2126407.8 / best_qc, 3),
        "tri_hal": p_tri.stdout.strip(),
        "kmx_v46": p_v46.stdout.strip(),
        "candidates": results,
    }
    rep_path = ROOT / "iterations" / "v61_invsqrt_v43_report.json"
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n  [TRI-HAL] {p_tri.stdout.strip()}")
    print(f"  [KMX-V46] {p_v46.stdout.strip()}")
    print(
        f"  [RULE 2 GATE] Best v43: {best_rec['label']} Q={best_rec['Q']} Q*C={best_qc:,.1f} "
        f"({best_rec['speedup_vs_ref']}x ref = {report['gain_vs_v34_q44']}x better than v34!) | "
        f"promoted_over_v42={promoted}"
    )


if __name__ == "__main__":
    main()
