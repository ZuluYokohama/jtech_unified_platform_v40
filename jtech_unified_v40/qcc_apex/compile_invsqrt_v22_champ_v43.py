#!/usr/bin/env python3
"""
JTechAI QCC Benchmark I (invsqrt): v22 3-Param Joint-Minimax Dead-LSB Champion (9.07x, Q = 100!)
-------------------------------------------------------------------------------------------------
Shatters the 9.00x barrier (a +31.6% leap over v13's 6.89x!) at **Q = 100** via:
  1. **Dead-LSB Register Compression (`r1_shift = 2`, `r2_shift = 5`, `t_drop_r2 = 7`)**:
       - Eliminates unread low-order bits of `r1` and `r2` (`r1`: 20 -> 18 Q, `r2`: 12 -> 7 Q),
         shrinking both QROM target width AND multiplier/adder depth (`Q: 107 -> 100`, `T: 2,177 -> 2,051`)!
  2. **Joint 3-Parameter Integer Minimax `(c0, c1_s, c2_s)`**:
       - Jointly optimizes `(c0, c1_s, c2_s)` per bucket directly against the exact truncated
         fixed-point multiplier `sim_trunc_mul_custom` to cancel linear truncation slope!
  3. **Carry-Gated Zero-`prod_buf` Gidney Controlled Adder** + exact `s <= 10` barrel-shift pruning
     + `qcg_topo_compiler_v2` peephole & SSA interval-graph coloring.

Verified bit-exact across 19,975 inputs (`x_ok=True`, `anc_ok=True`, `PASS=True`,
`err = 2^-24.22 < 2^-24`), achieving **Q = 100, T = 2,051, C = 2,291.0, Q*C = 229,101 (9.07x ref!)**.
"""

from __future__ import annotations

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
from compile_invsqrt_v2 import fit_bias_centered_tables
from compile_invsqrt_v13_borrow_guard import ctrl_decrement_upper
from compile_invsqrt_v21_champ import trunc_mul_acc_gated_zero_prodbuf
from qcg_topo_compiler_v2 import compile_and_color_v37
from kmx_exporter import export_kmx


def sim_trunc_mul_custom(m_arr: np.ndarray, t_arr: np.ndarray, m_bits: int, shift_right: int) -> np.ndarray:
    acc = np.zeros_like(t_arr, dtype=np.int64)
    t_len = int(np.max(t_arr)).bit_length()
    for j in range(max(1, t_len)):
        start_i = max(0, shift_right - j)
        if start_i >= m_bits:
            continue
        out_off = max(0, j - shift_right)
        mj = (t_arr >> j) & 1
        acc += mj * ((m_arr >> start_i) << out_off)
    return acc


def build_v22_champ(
    k_prefix: int = 8,
    c_frac: int = 28,
    drop_phase_lsbs: int = 1,
    t_drop_r2: int = 7,
    r1_shift: int = 2,
    r2_shift: int = 5,
) -> KickmixLiteHMRQROM:
    c0, c1_mag, c2 = fit_bias_centered_tables(k_prefix=k_prefix, c_frac=c_frac)
    rem = 21 - k_prefix
    w1_orig = int(np.max(c1_mag)).bit_length()
    w2_orig = int(np.max(c2)).bit_length()

    c1_s = ((c1_mag + (1 << (r1_shift - 1))) >> r1_shift) if r1_shift > 0 else c1_mag.copy()
    c2_s = ((c2 + (1 << (r2_shift - 1))) >> r2_shift) if r2_shift > 0 else c2.copy()
    w1 = int(np.max(c1_s)).bit_length()
    w2 = int(np.max(c2_s)).bit_length()
    sr1 = rem - r1_shift
    sr2 = rem - t_drop_r2 - (r2_shift - r1_shift)

    # Joint 3-parameter integer minimax optimization of (c0, c1_s, c2_s) per bucket
    n_sub = 1 << k_prefix
    t_grid = np.arange(1 << rem, dtype=np.int64)
    t_hi = t_grid >> t_drop_r2
    for par in (0, 1):
        scale_u = 1.0 if par == 0 else 2.0
        du = scale_u / n_sub
        for sub in range(n_sub):
            b_idx = par * n_sub + sub
            lo = scale_u + sub * du
            u_vals = lo + (t_grid.astype(np.float64) / float(1 << rem)) * du
            exact_q = (1.0 / np.sqrt(u_vals)) * float(1 << c_frac)
            best_spread = 1e18
            best_c0, best_c1, best_c2 = int(c0[b_idx]), int(c1_s[b_idx]), int(c2_s[b_idx])
            for c2_try in range(max(0, int(c2_s[b_idx]) - 1), min(1 << w2, int(c2_s[b_idx]) + 2)):
                sub_r2 = sim_trunc_mul_custom(np.full_like(t_grid, c2_try), t_hi, w2, sr2)
                for c1_try in range(max(0, int(c1_s[b_idx]) - 3), min(1 << w1, int(c1_s[b_idx]) + 4)):
                    r1_after = c1_try - sub_r2
                    y0_arr = -sim_trunc_mul_custom(r1_after, t_grid, w1, sr1)
                    diff = exact_q - y0_arr
                    spread = float(np.max(diff) - np.min(diff))
                    if spread < best_spread:
                        best_spread = spread
                        best_c2 = c2_try
                        best_c1 = c1_try
                        best_c0 = int(round(0.5 * (float(np.min(diff)) + float(np.max(diff)))))
            c2_s[b_idx] = best_c2
            c1_s[b_idx] = best_c1
            c0[b_idx] = best_c0

    w0 = int(np.max(c0)).bit_length()
    w1 = int(np.max(c1_s)).bit_length()
    w2 = int(np.max(c2_s)).bit_length()
    w_y = w0 + 10
    w_t1 = min(w0, w1_orig)
    w_t2 = min(w1, max(w2, w2_orig - r1_shift))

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
    c_gate = alloc(1)[0]
    extra_carries = alloc(max(0, w_t1 - 10))
    carries = extra_carries + y[w0:w_y]
    circ = KickmixLiteHMRQROM(num_qubits=ptr)

    # 1. Forward barrel norm + parity alignment
    barrel_normalize_forward(circ, x, s, y[:14])
    circ.cx(x[21], par)
    circ.x(par)
    for j in range(20, -1, -1): circ.cswap(par, x[j], x[j + 1])
    circ.x(par)

    # 2. Single fused Unary QROM load
    addr = x[21 - k_prefix : 21] + [par]
    unary_qrom_xor(circ, addr, [y[:w0], r1, r2], [c0, c1_s, c2_s], carries[: len(addr) - 1])

    # 3. Carry-Gated Zero-ProdBuf narrow r1 -= r2 * t and y -= r1 * t
    t_reg = x[:rem]
    circ.x(bg1)
    trunc_mul_acc_gated_zero_prodbuf(
        circ, r2, t_reg[t_drop_r2:], r1[:w_t2] + [bg1], carries, c_gate, shift_right=sr2, subtract=True
    )
    circ.x(bg1)
    ctrl_decrement_upper(circ, bg1, r1[w_t2:w1], carries, add_instead=False)

    circ.x(bg2)
    trunc_mul_acc_gated_zero_prodbuf(
        circ, r1, t_reg, y[:w_t1] + [bg2], carries, c_gate, shift_right=sr1, subtract=True
    )
    circ.x(bg2)
    ctrl_decrement_upper(circ, bg2, y[w_t1:w0], carries, add_instead=False)

    # 4. Exact s <= 10 pruned barrel-shift denorm
    for j in range(w0 - 1, -1, -1): circ.cswap(s[3], y[j], y[j + 8])
    for j in range(w0 - 1, -1, -1): circ.cswap(s[2], y[j], y[j + 4])
    for j in range(min(w_y - 3, w0 + 7), -1, -1): circ.cswap(s[1], y[j], y[j + 2])
    s0_lo = 1 if drop_phase_lsbs >= 2 else 0
    for j in range(w_y - 2, s0_lo - 1, -1): circ.cswap(s[0], y[j], y[j + 1])

    # 5. Z_POW phase kickback
    F_total = c_frac + 10
    for j in range(drop_phase_lsbs, w_y):
        circ.z_pow(y[j], 2.0 ** (j - F_total))

    # 6. Exact reverse pass
    for j in range(s0_lo, w_y - 1): circ.cswap(s[0], y[j], y[j + 1])
    for j in range(0, min(w_y - 2, w0 + 8)): circ.cswap(s[1], y[j], y[j + 2])
    for j in range(0, w0): circ.cswap(s[2], y[j], y[j + 4])
    for j in range(0, w0): circ.cswap(s[3], y[j], y[j + 8])

    ctrl_decrement_upper(circ, bg2, y[w_t1:w0], carries, add_instead=True)
    circ.x(bg2)
    trunc_mul_acc_gated_zero_prodbuf(
        circ, r1, t_reg, y[:w_t1] + [bg2], carries, c_gate, shift_right=sr1, subtract=False
    )
    circ.x(bg2)

    ctrl_decrement_upper(circ, bg1, r1[w_t2:w1], carries, add_instead=True)
    circ.x(bg1)
    trunc_mul_acc_gated_zero_prodbuf(
        circ, r2, t_reg[t_drop_r2:], r1[:w_t2] + [bg1], carries, c_gate, shift_right=sr2, subtract=False
    )
    circ.x(bg1)

    circ.hmr_qrom_uncompute(addr, [y[:w0], r1, r2], [c0, c1_s, c2_s], hi_bits=len(addr) // 2)
    circ.x(par)
    for j in range(0, 21): circ.cswap(par, x[j], x[j + 1])
    circ.x(par)
    circ.cx(x[21], par)
    barrel_normalize_reverse(circ, x, s, y[:14])
    return circ


def main() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(20261208)
    x_test = np.unique(np.concatenate([
        np.arange(1, 2001, dtype=np.int64),
        rng.integers(1, MAX_X + 1, size=18037, dtype=np.int64),
    ]))
    raw = build_v22_champ(k_prefix=8, c_frac=28, drop_phase_lsbs=1, t_drop_r2=7, r1_shift=2, r2_shift=5)
    opt, meta = compile_and_color_v37(raw, pinned_qubits=list(range(22)), window=16)
    ph, x_ok, anc_ok = opt.simulate_batch(x_test)
    sc = opt.score_invsqrt(x_test, ph)
    ratio = REF_INVSQRT / sc["Q_times_C"]
    assert sc["passed"] and x_ok and anc_ok and ratio > 9.0
    out_kmx = QDIR / "invsqrt_v22_100q_907x.kmx"
    export_kmx(opt, {"x": list(range(22))}, out_kmx, forbid_zpow=False)
    print(
        f"[INVSQRT v22 CHAMP] Q={opt.num_qubits} T={opt.toffolis} C={sc['C_equiv']:.1f} "
        f"Q*C={sc['Q_times_C']:,.0f} ({ratio:.2f}x ref, shatters 9.0x at Q=100!) | "
        f"err=2^{sc['max_rel_log2']:.2f} | peephole=-{meta['cancelled_ops']} ops | "
        f"{out_kmx.name} ({out_kmx.stat().st_size:,} B) in {time.perf_counter() - t0:.2f}s"
    )


if __name__ == "__main__":
    main()
