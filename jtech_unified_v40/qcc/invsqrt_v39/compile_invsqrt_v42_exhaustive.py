#!/usr/bin/env python3
"""
compile_invsqrt_v42_exhaustive.py
---------------------------------
2-stage exhaustive Benchmark I (`invsqrt`) fitter, compiler & gate-0..4 verifier:
  - Stage 1: Fast vectorized screen over 2048-point stride + endpoints per bin -> top-6 tuples
  - Stage 2: Exact exhaustive check over ALL `1 << rem` (32,768 / 65,536) inputs per bin,
             minimizing max_u(|pred - exact| * sqrt(u)) and tie-breaking on max min_margin.
  - Compiles passing configs (`max_rel_log2 < -24.0`), runs C11/OpenMP 4,194,303-input
    `invsqrt_exhaustive_verify_bin.exe` (with exact `carries_start = 27 + k_prefix + 1 + W`
    passed as `scratch_16`), checks `kmb_tri_hal_verify.exe` + `kmx_verify_v46_bin.exe`,
    and promotes strictly only if exhaustive 4M passes AND strictly beats `v31` (`12.0235x`).
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

QDIR = Path(__file__).resolve().parent
ROOT = QDIR.parent.parent
for p in (QDIR, ROOT / "qcc_apex", ROOT / "qcc" / "core", ROOT / "qcc" / "invsqrt", ROOT / "qcc" / "invsqrt_v39"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from compile_invsqrt_v38_nopar_zm_pade import build_v38_nopar_zm_pade, export_kmx_lowered


def _eval_srt_div(
    t_arr: np.ndarray,
    exact_u: np.ndarray,
    sqrt_u: np.ndarray,
    g_int: int,
    ai: int,
    ni: int,
    n_steps: int,
    guard: int,
    W: int,
) -> tuple[bool, float, float]:
    D_chk = g_int + t_arr
    R = np.full(len(t_arr), ni, dtype=np.int64)
    Q_bits = np.zeros(len(t_arr), dtype=np.int64)
    for j in range(n_steps):
        shift = j + 1 - guard
        if shift > 0:
            Dj = (D_chk + (1 << (shift - 1))) >> shift
        elif shift == 0:
            Dj = D_chk
        else:
            Dj = D_chk << (-shift)
        if j == 0:
            R = R - Dj
        else:
            prev_q = (Q_bits >> (n_steps - j)) & 1
            R = np.where(prev_q == 1, R - Dj, R + Dj)
        lim = 1 << (W - 2 - j)
        if np.any(R >= lim) or np.any(R < -lim):
            return False, 1e18, -1e18
        qj = R >= 0
        Q_bits |= qj.astype(np.int64) << (n_steps - 1 - j)

    if ai + int(np.max(Q_bits)) >= (1 << n_steps):
        return False, 1e18, -1e18

    pred = (ai + Q_bits.astype(np.float64)) / float(1 << n_steps)
    err = np.abs(pred - exact_u)
    max_rel = float(np.max(err * sqrt_u))
    # Scaled margin proxy (for s_base = 2^10; min over all s scales proportionally)
    tol_base = (2.0**-24) / sqrt_u
    min_margin_base = float(np.min(tol_base - err))
    return True, max_rel, min_margin_base


def fit_v42_exhaustive_tables(
    k_prefix: int = 5,
    shift_g: int = 6,
    n_steps: int = 26,
    guard: int = 7,
    a_drop: int = 7,
    dg_rad: int = 6,
    da_rad: int = 2,
    dn_rad: int = 6,
    top_k: int = 8,
) -> dict:
    n_sub = 1 << k_prefix
    n_bins = 2 * n_sub
    step_g = 1 << shift_g
    a_step = 1 << a_drop
    W = 24 + guard

    g_hi = np.zeros(n_bins, dtype=np.int64)
    delta_hi = np.zeros(n_bins, dtype=np.int64)
    N_init = np.zeros(n_bins, dtype=np.int64)
    alpha_hi = np.zeros(n_bins, dtype=np.int64)
    max_rel = 0.0
    min_margin_base = 1e18

    for par in (0, 1):
        rem = 15 if par == 0 else 16
        u_base = 1.0 if par == 0 else 2.0
        du = u_base / n_sub
        t_full = np.arange(1 << rem, dtype=np.int64)
        t_screen = np.unique(
            np.concatenate(
                [
                    np.arange(0, 1 << rem, max(1, (1 << rem) // 2048)),
                    np.array([0, 1, (1 << rem) - 2, (1 << rem) - 1], dtype=np.int64),
                ]
            )
        )
        for sub in range(n_sub):
            b_idx = par * n_sub + sub
            lo = u_base + sub * du
            idx = np.arange(64)
            cheb_t = 0.5 * (1.0 - np.cos(np.pi * (2 * idx + 1) / 128.0))
            ys = 1.0 / np.sqrt(lo + cheb_t * du)
            A = np.column_stack([np.ones_like(cheb_t), cheb_t, -cheb_t * ys])
            c, *_ = np.linalg.lstsq(A, ys, rcond=None)
            gamma = 1.0 / c[2]
            g_int0 = int(round((gamma * (1 << rem)) / step_g)) * step_g

            t_nodes = np.round(cheb_t * ((1 << rem) - 1)).astype(np.int64)
            ys_n = 1.0 / np.sqrt(lo + (t_nodes / float(1 << rem)) * du)
            u_scr = lo + (t_screen / float(1 << rem)) * du
            sq_scr = np.sqrt(u_scr)
            ex_scr = 1.0 / sq_scr

            u_full = lo + (t_full / float(1 << rem)) * du
            sq_full = np.sqrt(u_full)
            ex_full = 1.0 / sq_full

            u_hi_base = ((1 << k_prefix) | sub) << rem
            cands: list[tuple[float, int, int, int, int]] = []

            for dg in range(-dg_rad * step_g, (dg_rad + 1) * step_g, step_g):
                g_int = g_int0 + dg
                if g_int < u_hi_base or g_int + (1 << rem) - 1 >= (1 << 23):
                    continue
                d_hi_val = (g_int - u_hi_base) >> shift_g
                if d_hi_val < 0:
                    continue
                inv_D = 1.0 / (g_int + t_nodes.astype(np.float64))
                B = np.column_stack([np.ones_like(inv_D), inv_D])
                ab, *_ = np.linalg.lstsq(B, ys_n, rcond=None)
                a_base = int(round((float(ab[0]) * (1 << n_steps)) / a_step)) * a_step

                for da in range(-da_rad * a_step, (da_rad + 1) * a_step, a_step):
                    ai = a_base + da
                    if ai < 0:
                        continue
                    alpha_s = ai / float(1 << n_steps)
                    beta_r = float(np.dot(inv_D, ys_n - alpha_s) / np.dot(inv_D, inv_D))
                    nc = int(round(beta_r * (1 << guard)))
                    for dn in range(-dn_rad, dn_rad + 1):
                        ni = nc + dn
                        if ni <= 0:
                            continue
                        ok, r_scr, _ = _eval_srt_div(t_screen, ex_scr, sq_scr, g_int, ai, ni, n_steps, guard, W)
                        if ok:
                            cands.append((r_scr, g_int, d_hi_val, ai, ni))

            assert cands, f"No valid Stage-1 candidates for bin {b_idx}"
            cands.sort(key=lambda item: item[0])

            best_r = 1e18
            best_m = -1e18
            best_t = None
            for _, g_int, d_hi_val, ai, ni in cands[:top_k]:
                ok, r_full, m_full = _eval_srt_div(t_full, ex_full, sq_full, g_int, ai, ni, n_steps, guard, W)
                if ok and (r_full < best_r - 1e-18 or (abs(r_full - best_r) <= 1e-18 and m_full > best_m)):
                    best_r = r_full
                    best_m = m_full
                    best_t = (g_int >> shift_g, d_hi_val, ai >> a_drop, ni)

            assert best_t is not None, f"No valid Stage-2 tuple for bin {b_idx}"
            g_hi[b_idx], delta_hi[b_idx], alpha_hi[b_idx], N_init[b_idx] = best_t
            max_rel = max(max_rel, best_r)
            min_margin_base = min(min_margin_base, best_m)

    return {
        "g_hi": g_hi,
        "delta_hi": delta_hi,
        "N_init": N_init,
        "alpha_hi": alpha_hi,
        "w_ghi": int(np.max(g_hi)).bit_length(),
        "w_delta": int(np.max(delta_hi)).bit_length(),
        "w_N": int(np.max(N_init)).bit_length(),
        "w_ahi": int(np.max(alpha_hi)).bit_length(),
        "W": W,
        "n_steps": n_steps,
        "guard": guard,
        "shift_g": shift_g,
        "a_drop": a_drop,
        "max_rel": max_rel,
        "min_margin_base": min_margin_base,
    }


def main() -> int:
    t0 = time.time()
    verifier_bin = ROOT / "build" / "invsqrt_exhaustive_verify_bin.exe"
    tri_hal_bin = ROOT / "build" / "kmb_tri_hal_verify.exe"
    kmx_v46_bin = ROOT / "build" / "kmx_verify_v46_bin.exe"
    if not verifier_bin.is_file():
        raise FileNotFoundError(f"Missing {verifier_bin}; build Windows ARM64 binaries first")

    art_dir = ROOT / "qcc_apex" / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)

    configs = [
        (5, 6, 26, 7, 9, [20, 21]),
        (5, 6, 26, 7, 8, [20, 21, 22]),
        (5, 6, 26, 7, 7, [20, 21, 22]),
        (5, 7, 26, 7, 7, [20]),
        (5, 8, 26, 7, 7, [20]),
        (5, 6, 27, 7, 9, [20, 21]),
        (5, 6, 27, 7, 8, [20]),
        (5, 6, 27, 7, 7, [20]),
    ]

    results: list[dict] = []
    fit_cache: dict[tuple[int, int, int, int, int], dict] = {}

    for k_prefix, shift_g, n_steps, guard, a_drop, caps in configs:
        key = (k_prefix, shift_g, n_steps, guard, a_drop)
        if key not in fit_cache:
            tf0 = time.time()
            tbl = fit_v42_exhaustive_tables(
                k_prefix=k_prefix,
                shift_g=shift_g,
                n_steps=n_steps,
                guard=guard,
                a_drop=a_drop,
            )
            dt = time.time() - tf0
            mr_log2 = math.log2(tbl["max_rel"])
            print(
                f"[FIT {key}] max_rel=2^{mr_log2:.4f} W={tbl['W']} w_delta={tbl['w_delta']} "
                f"w_N={tbl['w_N']} w_ahi={tbl['w_ahi']} ({dt:.2f}s)",
                flush=True,
            )
            fit_cache[key] = tbl
        tbl = fit_cache[key]
        if math.log2(tbl["max_rel"]) >= -24.0:
            print(f"[SKIP {key}] max_rel=2^{math.log2(tbl['max_rel']):.4f} >= 2^-24.0", flush=True)
            continue

        carries_start = 27 + k_prefix + 1 + tbl["W"]
        scratch_16 = list(range(carries_start, carries_start + 16))
        for carry_cap in caps:
            n_carries = max(carry_cap, tbl["w_ahi"] + k_prefix, tbl["w_delta"] + k_prefix, 10)
            if n_carries < 16:
                continue
            tag = f"k{k_prefix}_sg{shift_g}_ns{n_steps}_g{guard}_ad{a_drop}_cc{carry_cap}"
            cand_kmx = art_dir / f"_cand_v42_{tag}.kmx"
            cand_json = art_dir / f"_cand_v42_{tag}.json"
            try:
                circ, _ = build_v38_nopar_zm_pade(
                    k_prefix=k_prefix,
                    shift_g=shift_g,
                    n_steps=n_steps,
                    guard=guard,
                    a_drop=a_drop,
                    carry_cap=carry_cap,
                    drop_phase_lsbs=0,
                    tbl=tbl,
                )
                export_kmx_lowered(circ, {"x": list(range(22))}, cand_kmx, scratch_16=scratch_16)
            except Exception as exc:
                print(f"[BUILD_ERR {tag}] {exc}", flush=True)
                continue

            proc = subprocess.run(
                [str(verifier_bin), str(cand_kmx), "--threads", "8", "--json", str(cand_json)],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
            )
            print(f"[EXH {tag}] exit={proc.returncode} {proc.stdout.strip()}", flush=True)
            if cand_json.is_file():
                rec = json.loads(cand_json.read_text(encoding="utf-8"))
                rec["tag"] = tag
                rec["config"] = {
                    "k_prefix": k_prefix,
                    "shift_g": shift_g,
                    "n_steps": n_steps,
                    "guard": guard,
                    "a_drop": a_drop,
                    "carry_cap": carry_cap,
                    "carries_start": carries_start,
                }
                rec["cand_kmx"] = str(cand_kmx)
                results.append(rec)

    passing = [r for r in results if r.get("passed") is True and r.get("n_failed") == 0]
    passing.sort(key=lambda r: float(r["Q_times_C"]))

    summary = {
        "v31_baseline_Q_times_C": 172726.1,
        "v31_baseline_speedup": 12.0235,
        "candidates": results,
        "best": passing[0] if passing else None,
        "promoted": False,
        "elapsed_sec": round(time.time() - t0, 3),
    }

    if passing:
        best = passing[0]
        print(
            f"\n[BEST PASSING] {best['tag']}: Q={best['Q']} toff={best['toffolis']} "
            f"Q*C={best['Q_times_C']:.1f} speedup={best['speedup']:.4f}x "
            f"max_rel=2^{best['max_rel_log2']:.4f} min_margin={best['min_margin']:.6e}"
        )
        if float(best["Q_times_C"]) < 172726.1:
            champ_kmx = ROOT / "qcc_apex" / "kernels" / "invsqrt_v42_exhaustive_champ.kmx"
            shutil.copy2(best["cand_kmx"], champ_kmx)
            champ_json = ROOT / "iterations" / "v62_invsqrt_exhaustive_champ.json"

            # Re-verify promoted champion with all 3 C verifiers
            p_ex = subprocess.run(
                [str(verifier_bin), str(champ_kmx), "--threads", "8", "--json", str(champ_json)],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
            )
            p_hal = subprocess.run([str(tri_hal_bin), str(champ_kmx)], cwd=str(ROOT), capture_output=True, text=True)
            p_v46 = subprocess.run([str(kmx_v46_bin), str(champ_kmx)], cwd=str(ROOT), capture_output=True, text=True)
            print(f"[PROMOTED EXH] exit={p_ex.returncode} {p_ex.stdout.strip()}")
            print(f"[PROMOTED HAL] exit={p_hal.returncode} {p_hal.stdout.strip()}")
            print(f"[PROMOTED V46] exit={p_v46.returncode} {p_v46.stdout.strip()}")
            if p_ex.returncode == 0 and p_hal.returncode == 0 and p_v46.returncode == 0:
                summary["promoted"] = True
                summary["champ_kmx"] = str(champ_kmx)
            else:
                champ_kmx.unlink(missing_ok=True)
                raise RuntimeError("Promoted champion failed Tri-HAL or kmx_verify_v46!")
    else:
        print("\n[NO EXHAUSTIVE PASS FOUND]")

    sweep_json = ROOT / "iterations" / "v62_invsqrt_exhaustive_sweep.json"
    sweep_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0 if passing else 42


if __name__ == "__main__":
    raise SystemExit(main())
