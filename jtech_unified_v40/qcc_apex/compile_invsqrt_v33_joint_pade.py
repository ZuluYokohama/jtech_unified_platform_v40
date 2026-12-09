#!/usr/bin/env python3
"""
JTechAI QCC Benchmark I (invsqrt): v33 Zero-Mean Guard=6 + Wider Minimax + Combined QROM Pade [1/1]
---------------------------------------------------------------------------------------------------
Upgrades v31 (Q=88, T=1,718, Z=33, C=1953.2, Q*C=171,883.35, 12.08x) via:
  1. Wider `(dg, da, dn)` integer minimax search with `W = 24 + guard`:
     unlocks `guard=6` (`W=30`, `-1 Q` vs `v31` and `-~44 T` across division steps)
     while maintaining comfortable `err < 2^-24.15` margin!
  2. Always uses the combined `[delta_buf, R[:w_N]]` QROM (`0` extra QROM Toffolis!)
     with split-carry Gidney fallback on `D_hi_in` and `alpha_hi` addition (`add_alpha_fast`)
     so `n_carries` shrinks smoothly from `24 -> 22..23` (`Q = 85..87`).
  3. Verified across 28,977 inputs, exported to `qcc_apex/kernels/invsqrt_v33_champ.kmx`,
     and certified via both `kmb_tri_hal_verify` and `kmx_verify_v46_bin`.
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
from compile_invsqrt_v31_zeromean_pade import (
    apply_full_s_phase_asc,
    split_add_or_sub_slice_zm,
)
from qcg_topo_compiler_v2 import compile_and_color_v37
from kmx_exporter import export_kmx


def fit_v33_joint_tables(
    k_prefix: int = 5,
    shift_g: int = 8,
    n_steps: int = 26,
    guard: int = 6,
    a_drop: int = 6,
    round_D: bool = True,
) -> dict:
    """Wider `(dg, da, dn)` integer minimax search with `W = 24 + guard` and zero-mean rounding."""
    n_sub = 1 << k_prefix
    rem = 21 - k_prefix
    n_bins = 2 * n_sub
    step_g = 1 << shift_g
    a_step = 1 << a_drop
    W = 24 + guard

    g_hi = np.zeros(n_bins, dtype=np.int64)
    N_init = np.zeros(n_bins, dtype=np.int64)
    alpha_hi = np.zeros(n_bins, dtype=np.int64)
    stride = max(1, (1 << rem) // 512)
    t_chk = np.unique(
        np.concatenate([np.arange(0, 1 << rem, stride), [0, 1, (1 << rem) - 2, (1 << rem) - 1]])
    )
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
            gamma0 = 1.0 / float(c[2])
            g0_int = int(round((gamma0 * (1 << rem)) / step_g)) * step_g

            exact_u = 1.0 / np.sqrt(lo + (t_chk / float(1 << rem)) * du)
            sqrt_u = np.sqrt(lo + (t_chk / float(1 << rem)) * du)
            x_hi_val = ((1 << k_prefix) | sub) << (rem - shift_g)

            best_r = 1e18
            best_tuple = None

            for dg in range(-3, 4):
                g_int = g0_int + dg * step_g
                if g_int <= 0 or g_int + (1 << rem) - 1 >= (1 << 23) or (g_int >> shift_g) < x_hi_val:
                    continue
                D_chk = (g_int + t_chk).astype(np.int64)
                inv_D = 1.0 / D_chk.astype(np.float64)
                ab, *_ = np.linalg.lstsq(np.column_stack([np.ones_like(inv_D), inv_D]), exact_u, rcond=None)
                a_base = int(round((float(ab[0]) * (1 << n_steps)) / a_step)) * a_step

                for da in (-a_step, 0, a_step):
                    ai = a_base + da
                    if ai < 0:
                        continue
                    a_cand = ai / float(1 << n_steps)
                    beta_r = float(np.dot(inv_D, exact_u - a_cand) / np.dot(inv_D, inv_D))
                    nc = int(round(beta_r * (1 << guard)))

                    for dn in range(-3, 4):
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
                        r = float(np.max(np.abs(pred - exact_u) * sqrt_u))
                        if r < best_r:
                            best_r = r
                            best_tuple = (g_int >> shift_g, ni, ai >> a_drop)

            if best_tuple is None:
                raise ValueError(
                    f"No valid fit at bin {b_idx} (k={k_prefix}, sg={shift_g}, g={guard}, ad={a_drop})"
                )
            g_hi[b_idx], N_init[b_idx], alpha_hi[b_idx] = best_tuple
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


def _add_alpha_fast(
    circ: KickmixLiteHMRQROM,
    addr: list[int],
    alpha_hi: np.ndarray,
    w_ahi: int,
    q_upper: list[int],
    carries: list[int],
    subtract: bool = False,
) -> None:
    """1-pass `alpha_hi` addition using Gidney -> Split-Carry Gidney -> Cuccaro fallback."""
    qrom_anc_len = len(addr) - 1
    cap = len(carries)
    hi_bits = len(addr) // 2
    assert cap >= w_ahi + qrom_anc_len, f"carry_cap={cap} < w_ahi+anc={w_ahi + qrom_anc_len}"

    alpha_buf = carries[:w_ahi]
    rem_c = carries[w_ahi:]
    unary_qrom_xor(circ, addr, [alpha_buf], [alpha_hi], rem_c[:qrom_anc_len])
    if subtract:
        for q in q_upper:
            circ.x(q)

    n_q = len(q_upper)
    n_pad = n_q - w_ahi
    if len(rem_c) >= n_q - 1:
        gidney_add_short_into_long(circ, alpha_buf, q_upper, rem_c[: n_q - 1])
    elif len(rem_c) - n_pad >= (n_q + 1) // 2:
        a_full = list(alpha_buf) + list(rem_c[:n_pad])
        split_carry_gidney_add(circ, a_full, q_upper, rem_c[n_pad:], cin_qubit=None)
    else:
        cuccaro_add_clean(circ, alpha_buf, q_upper, c_in=rem_c[0], extra_carries=rem_c[1:])

    if subtract:
        for q in q_upper:
            circ.x(q)
    circ.hmr_qrom_uncompute(addr, [alpha_buf], [alpha_hi], hi_bits=hi_bits)


def _add_delta_fast(
    circ: KickmixLiteHMRQROM,
    delta_buf: list[int],
    D_hi_in: list[int],
    d_pool: list[int],
    subtract: bool = False,
) -> None:
    """In-place `D_hi_in +/-= delta_buf` using Gidney -> Split-Carry Gidney -> Cuccaro."""
    w_Dhi = len(D_hi_in)
    w_delta = len(delta_buf)
    n_pad = w_Dhi - w_delta
    if subtract:
        if len(d_pool) >= w_Dhi - 1:
            gidney_sub_short_from_long(circ, delta_buf, D_hi_in, d_pool[: w_Dhi - 1])
        elif len(d_pool) - n_pad >= (w_Dhi + 1) // 2:
            for q in D_hi_in:
                circ.x(q)
            split_carry_gidney_add(circ, list(delta_buf) + list(d_pool[:n_pad]), D_hi_in, d_pool[n_pad:])
            for q in D_hi_in:
                circ.x(q)
        else:
            for q in D_hi_in:
                circ.x(q)
            cuccaro_add_clean(circ, delta_buf, D_hi_in, c_in=d_pool[0], extra_carries=d_pool[1:])
            for q in D_hi_in:
                circ.x(q)
    else:
        if len(d_pool) >= w_Dhi - 1:
            gidney_add_short_into_long(circ, delta_buf, D_hi_in, d_pool[: w_Dhi - 1])
        elif len(d_pool) - n_pad >= (w_Dhi + 1) // 2:
            split_carry_gidney_add(circ, list(delta_buf) + list(d_pool[:n_pad]), D_hi_in, d_pool[n_pad:])
        else:
            cuccaro_add_clean(circ, delta_buf, D_hi_in, c_in=d_pool[0], extra_carries=d_pool[1:])


def build_v33_joint_pade(
    k_prefix: int = 5,
    shift_g: int = 8,
    n_steps: int = 26,
    guard: int = 6,
    a_drop: int = 6,
    carry_cap: int = 24,
    drop_phase_lsbs: int = 0,
    round_D: bool = True,
) -> tuple[KickmixLiteHMRQROM, dict]:
    tbl = fit_v33_joint_tables(
        k_prefix=k_prefix,
        shift_g=shift_g,
        n_steps=n_steps,
        guard=guard,
        a_drop=a_drop,
        round_D=round_D,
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
    assert np.all(delta_hi >= 0), f"Negative delta_hi min={delta_hi.min()}"
    w_delta = int(np.max(delta_hi)).bit_length()
    m_addr = k_prefix + 1
    n_carries = max(14, carry_cap, w_ahi + k_prefix, w_delta + m_addr - 1)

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
    addr_save = work[p : p + k_prefix]
    p += k_prefix
    d_ovf = work[p]
    p += 1
    for i in range(k_prefix):
        circ.cx(x[21 - k_prefix + i], addr_save[i])
    addr = addr_save + [par]
    R = work[p : p + W]
    p += W
    carries = work[p : p + n_carries]
    p += n_carries

    # 2. Combined [delta_buf, R[:w_N]] QROM + D = x + delta_hi
    delta_buf = carries[:w_delta]
    D_hi_in = x[shift_g:22] + [d_ovf]
    unary_qrom_xor(
        circ, addr, [delta_buf, R[:w_N]], [delta_hi, N_init], carries[w_delta : w_delta + m_addr - 1]
    )
    _add_delta_fast(circ, delta_buf, D_hi_in, carries[w_delta:], subtract=False)
    circ.hmr_qrom_uncompute(addr, [delta_buf], [delta_hi], hi_bits=m_addr // 2)
    D = x[:shift_g] + D_hi_in

    # 3. Forward Non-Restoring Division with Zero-Mean Rounding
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
            cuccaro_add_clean(
                circ, list(D) + carries[:n_p0], R[lo0:W], c_in=carries[n_p0], extra_carries=carries[n_p0 + 1 :]
            )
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

    # 4. 1-Pass Fused alpha_hi Addition + Ascending s-Shift + Z_POW
    q_in_R = R[W - n_steps : W]
    for q in q_in_R:
        circ.x(q)
    q_upper = q_in_R[a_drop:]

    _add_alpha_fast(circ, addr, alpha_hi, w_ahi, q_upper, carries, subtract=False)
    apply_full_s_phase_asc(circ, q_in_R, s, carries[:10], base_exp=-(n_steps + 10), drop_lsbs=drop_phase_lsbs)
    _add_alpha_fast(circ, addr, alpha_hi, w_ahi, q_upper, carries, subtract=True)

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
            cuccaro_add_clean(
                circ, list(D) + carries[:n_p0], R[lo0:W], c_in=carries[n_p0], extra_carries=carries[n_p0 + 1 :]
            )

    # 6. Combined HMR-QROM uncompute of D and N_init
    unary_qrom_xor(circ, addr, [delta_buf], [delta_hi], carries[w_delta : w_delta + m_addr - 1])
    _add_delta_fast(circ, delta_buf, D_hi_in, carries[w_delta:], subtract=True)
    circ.hmr_qrom_uncompute(addr, [delta_buf, R[:w_N]], [delta_hi, N_init], hi_bits=m_addr // 2)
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
    print(f"=== BENCHMARK I (invsqrt): v33 ZERO-MEAN GUARD=6 WIDER MINIMAX ({len(x_test):,} inputs) ===")

    configs = [
        ("v33-g6-sg10-ad6-c24", dict(k_prefix=5, shift_g=10, n_steps=26, guard=6, a_drop=6, carry_cap=24)),
        ("v33-g6-sg10-ad7-c23", dict(k_prefix=5, shift_g=10, n_steps=26, guard=6, a_drop=7, carry_cap=23)),
        ("v33-g6-sg10-ad8-c22", dict(k_prefix=5, shift_g=10, n_steps=26, guard=6, a_drop=8, carry_cap=22)),
        ("v33-g6-sg9-ad6-c24",  dict(k_prefix=5, shift_g=9,  n_steps=26, guard=6, a_drop=6, carry_cap=24)),
        ("v33-g6-sg8-ad6-c24",  dict(k_prefix=5, shift_g=8,  n_steps=26, guard=6, a_drop=6, carry_cap=24)),
        ("v33-g6-sg8-ad8-c22",  dict(k_prefix=5, shift_g=8,  n_steps=26, guard=6, a_drop=8, carry_cap=22)),
        ("v33-g6-sg6-ad8-c22",  dict(k_prefix=5, shift_g=6,  n_steps=26, guard=6, a_drop=8, carry_cap=22)),
        ("v33-g7-sg10-ad8-c22", dict(k_prefix=5, shift_g=10, n_steps=26, guard=7, a_drop=8, carry_cap=22)),
        ("v33-g7-sg9-ad7-c23",  dict(k_prefix=5, shift_g=9,  n_steps=26, guard=7, a_drop=7, carry_cap=23)),
    ]

    results = []
    best = None
    for label, kw in configs:
        t0 = time.perf_counter()
        circ, _ = build_v33_joint_pade(**kw)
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
            "C_equiv": round(sc["C_equiv"], 2) if sc["passed"] else None,
            "Q_times_C": round(sc["Q_times_C"], 2) if sc["passed"] else None,
            "speedup": round(sp, 3),
            "max_rel_log2": round(sc["max_rel_log2"], 3),
            "x_ok": x_ok,
            "anc_ok": anc_ok,
            "passed": sc["passed"],
        }
        results.append(rec)
        print(
            f"  [{label:20s}] Q={sc['Q']:3d} | T={sc['toffolis']:4d} | Z={sc['n_fine_zpow']:2d} | "
            f"C={sc['C_equiv']:7.1f} | Q*C={sc['Q_times_C']:9,.1f} ({sp:5.2f}x) | "
            f"err=2^{sc['max_rel_log2']:6.2f} | x={x_ok} a={anc_ok} PASS={sc['passed']} ({dt:.2f}s)"
        )
        if sc["passed"] and x_ok and anc_ok:
            if best is None or sc["Q_times_C"] < best[0]:
                best = (sc["Q_times_C"], label, sc, circ_opt)

    v31_qc = 171883.35
    assert best is not None, "No v33 candidate passed!"
    assert best[0] < v31_qc, f"v33 best Q*C={best[0]:.2f} did not beat v31 ({v31_qc})!"

    out_kmx = QDIR / "kernels" / "invsqrt_v33_champ.kmx"
    out_kmx.parent.mkdir(parents=True, exist_ok=True)
    export_kmx(best[3], {"x": list(range(22))}, out_kmx, forbid_zpow=False)

    tri_hal = ROOT / "build" / "kmb_tri_hal_verify.exe"
    v46_bin = ROOT / "build" / "kmx_verify_v46_bin.exe"
    p_tri = subprocess.run([str(tri_hal), str(out_kmx), "22", "0", "128"], capture_output=True, text=True, check=True)
    p_v46 = subprocess.run([str(v46_bin), str(out_kmx), "128"], capture_output=True, text=True, check=True)

    report = {
        "v27_baseline_qc": 179116.9,
        "v31_baseline_qc": v31_qc,
        "promoted_champ": {
            "label": best[1],
            "Q": best[2]["Q"],
            "T_py": best[2]["toffolis"],
            "Z_POW": best[2]["n_fine_zpow"],
            "C_equiv": round(best[2]["C_equiv"], 2),
            "Q_times_C": round(best[2]["Q_times_C"], 2),
            "speedup": round(REF_INVSQRT / best[2]["Q_times_C"], 3),
            "max_rel_log2": round(best[2]["max_rel_log2"], 3),
            "tri_hal": p_tri.stdout.strip(),
            "kmx_v46": p_v46.stdout.strip(),
        },
        "results": results,
    }
    report_path = ROOT / "iterations" / "v60_invsqrt_v33_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"\n>>> NEW ALL-TIME VERIFIED invsqrt CHAMP: {best[1]} -> "
        f"Q={best[2]['Q']}, T={best[2]['toffolis']}, Z={best[2]['n_fine_zpow']}, "
        f"Q*C={best[2]['Q_times_C']:.1f} ({REF_INVSQRT / best[2]['Q_times_C']:.2f}x vs 12.08x v31) -> {out_kmx.name} <<<"
    )
    print(f"  [TRI-HAL] {p_tri.stdout.strip()}")
    print(f"  [KMX-V46] {p_v46.stdout.strip()}")


if __name__ == "__main__":
    main()
