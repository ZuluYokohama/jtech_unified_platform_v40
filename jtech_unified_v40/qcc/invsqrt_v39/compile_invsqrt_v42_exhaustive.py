#!/usr/bin/env python3
"""
compile_invsqrt_v42_exhaustive.py
---------------------------------
2-stage exhaustive Benchmark I (`invsqrt`) fitter, minimax margin optimizer & C11 verifier:
  - Supports `--max-x` (default `3133452` = official Benchmark I bound `3*(2^10 - 2)^2`, or `4194303`)
  - Stage 1: Fast vectorized screen over 2048-point stride + endpoints per bin -> top-10 tuples
  - Stage 2: Exact exhaustive evaluation over ALL `1 << rem` (32,768 / 65,536) inputs per bin,
             minimizing worst relative error `|pred - exact| * sqrt(u)` and maximizing `min_margin`
             (with exact `s >= 1` weighting on `u >= max_x` bins!)
  - Tests wider `guard = 6` (`Q = 85`) & `guard = 7` (`Q = 85..87`) configs + optional zero-T
    fine-`Z_POW` scalar `(1 + delta)` minimax centering
  - Verifies every candidate with `build/invsqrt_exhaustive_verify_bin.exe`, `kmb_tri_hal_verify.exe`,
    and `kmx_verify_v46_bin.exe`, promoting ONLY if strictly passing & beating `12.0286x`.
"""

from __future__ import annotations

import argparse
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
    min_s_pow: int = 0,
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
    # For bins only reachable when s >= 1 (i.e. u / 2^20 * 2^20 >= max_x), min tol(x) scales by 2^(min_s_pow - 10)
    scale_s = float(2.0 ** (min_s_pow - 10))
    tol_eff = scale_s * (2.0**-24) / sqrt_u
    min_margin = float(np.min(tol_eff - scale_s * err))
    return True, max_rel, min_margin


def fit_v42_exhaustive_tables(
    k_prefix: int = 5,
    shift_g: int = 6,
    n_steps: int = 26,
    guard: int = 7,
    a_drop: int = 8,
    dg_rad: int = 8,
    da_rad: int = 3,
    dn_rad: int = 8,
    top_k: int = 10,
    max_x: int = 3133452,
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
    min_margin_est = 1e18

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
            u_hi_base = ((1 << k_prefix) | sub) << rem
            # Check if smallest u in this bin exceeds max_x -> requires s >= 1 (two pairs of leading zero pairs -> +1 scale)
            min_s = 1 if u_hi_base > max_x else 0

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

            cands: list[tuple[float, float, int, int, int, int]] = []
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
                        ok, r_scr, m_scr = _eval_srt_div(
                            t_screen, ex_scr, sq_scr, g_int, ai, ni, n_steps, guard, W, min_s_pow=min_s
                        )
                        if ok:
                            cands.append((-m_scr, r_scr, g_int, d_hi_val, ai, ni))

            assert cands, f"No valid Stage-1 candidates for bin {b_idx}"
            # Keep top_k by min_margin AND top_k by max_rel so neither criterion misses the global winner
            by_margin = sorted(cands, key=lambda x: x[0])[:top_k]
            by_rel = sorted(cands, key=lambda x: x[1])[:top_k]
            seen = set()
            merged = []
            for item in by_margin + by_rel:
                k4 = (item[2], item[3], item[4], item[5])
                if k4 not in seen:
                    seen.add(k4)
                    merged.append(k4)

            best_m = -1e18
            best_r = 1e18
            best_t = None
            for g_int, d_hi_val, ai, ni in merged:
                ok, r_full, m_full = _eval_srt_div(
                    t_full, ex_full, sq_full, g_int, ai, ni, n_steps, guard, W, min_s_pow=min_s
                )
                if ok:
                    # Prefer larger min_margin once safely inside tolerance, else smaller max_rel
                    if (m_full > 0 and best_m <= 0) or (
                        (m_full > 0) == (best_m > 0) and (m_full > best_m + 1e-18 or (abs(m_full - best_m) <= 1e-18 and r_full < best_r))
                    ):
                        best_m = m_full
                        best_r = r_full
                        best_t = (g_int >> shift_g, d_hi_val, ai >> a_drop, ni)

            assert best_t is not None, f"No valid Stage-2 tuple for bin {b_idx}"
            g_hi[b_idx], delta_hi[b_idx], alpha_hi[b_idx], N_init[b_idx] = best_t
            max_rel = max(max_rel, best_r)
            min_margin_est = min(min_margin_est, best_m)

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
        "min_margin_est": min_margin_est,
    }


def make_fine_scaled_angles(n_steps: int, delta: float) -> list[float]:
    base_exp = -(n_steps + 10)
    angles = []
    for j in range(n_steps + 10):
        ang = 2.0 ** (base_exp + j)
        # Preserve Clifford/T top angles (>= 0.125 turns) untouched; scale only fine Z_POW angles!
        if ang < 0.125 - 1e-12:
            ang = ang * (1.0 + delta)
        angles.append(ang)
    return angles


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-x", type=int, default=3133452)
    args = parser.parse_args()

    t0 = time.time()
    verifier_bin = ROOT / "build" / "invsqrt_exhaustive_verify_bin.exe"
    tri_hal_bin = ROOT / "build" / "kmb_tri_hal_verify.exe"
    kmx_v46_bin = ROOT / "build" / "kmx_verify_v46_bin.exe"
    for b in (verifier_bin, tri_hal_bin, kmx_v46_bin):
        if not b.is_file():
            raise FileNotFoundError(f"Missing {b}; build Windows ARM64 binaries first")

    art_dir = ROOT / "qcc_apex" / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)

    # Evaluate guard=6 (Q=85, ~1710-1738 T) AND guard=7 (Q=85..87)
    configs = [
        (5, 6, 26, 6, 8, [20]),
        (5, 6, 26, 6, 7, [20]),
        (5, 5, 26, 6, 8, [20]),
        (5, 5, 26, 6, 7, [20]),
        (5, 6, 26, 7, 9, [20]),
        (5, 6, 26, 7, 8, [20]),
        (5, 7, 26, 7, 7, [20]),
    ]

    results: list[dict] = []
    for k_prefix, shift_g, n_steps, guard, a_drop, caps in configs:
        key = (k_prefix, shift_g, n_steps, guard, a_drop)
        tf0 = time.time()
        tbl = fit_v42_exhaustive_tables(
            k_prefix=k_prefix,
            shift_g=shift_g,
            n_steps=n_steps,
            guard=guard,
            a_drop=a_drop,
            max_x=args.max_x,
        )
        dt = time.time() - tf0
        mr_log2 = math.log2(tbl["max_rel"])
        print(
            f"[FIT {key}] max_rel=2^{mr_log2:.4f} margin_est={tbl['min_margin_est']:.3e} "
            f"W={tbl['W']} w_delta={tbl['w_delta']} w_N={tbl['w_N']} w_ahi={tbl['w_ahi']} ({dt:.2f}s)",
            flush=True,
        )
        # Allow near-boundary guard=6 through to check scalar fine-angle centering if max_rel < 2^-23.80
        if mr_log2 >= -23.80:
            print(f"[SKIP {key}] max_rel=2^{mr_log2:.4f} too far above 2^-24.0", flush=True)
            continue

        carries_start = 27 + k_prefix + 1 + tbl["W"]
        scratch_16 = list(range(carries_start, carries_start + 16))
        for carry_cap in caps:
            n_carries = max(carry_cap, tbl["w_ahi"] + k_prefix, tbl["w_delta"] + k_prefix, 10)
            if n_carries < 16:
                continue
            tag = f"k{k_prefix}_sg{shift_g}_ns{n_steps}_g{guard}_ad{a_drop}_cc{carry_cap}"
            cand_kmx = art_dir / f"_cand_v64_{tag}.kmx"
            cand_json = art_dir / f"_cand_v64_{tag}.json"

            # Test delta=0 AND scalar fine-angle centering sweep if margin can be pushed higher
            best_c_rec = None
            for delta in (0.0, -1.2e-8, -6e-9, 6e-9, 1.2e-8):
                ang = None if delta == 0.0 else make_fine_scaled_angles(n_steps, delta)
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
                        custom_angles=ang,
                    )
                    out_kmx_d = art_dir / f"_cand_v64_{tag}_d{delta:+.1e}.kmx"
                    out_json_d = art_dir / f"_cand_v64_{tag}_d{delta:+.1e}.json"
                    export_kmx_lowered(circ, {"x": list(range(22))}, out_kmx_d, scratch_16=scratch_16)
                except Exception as exc:
                    print(f"[BUILD_ERR {tag}] {exc}", flush=True)
                    break

                proc = subprocess.run(
                    [str(verifier_bin), str(out_kmx_d), "--max-x", str(args.max_x), "--threads", "8", "--json", str(out_json_d)],
                    cwd=str(ROOT),
                    capture_output=True,
                    text=True,
                )
                if out_json_d.is_file():
                    rec = json.loads(out_json_d.read_text(encoding="utf-8"))
                    rec["tag"] = f"{tag}_d{delta:+.1e}"
                    rec["delta"] = delta
                    rec["cand_kmx"] = str(out_kmx_d)
                    if best_c_rec is None or (rec["passed"] and not best_c_rec["passed"]) or (
                        rec["passed"] and best_c_rec["passed"] and rec["Q_times_C"] < best_c_rec["Q_times_C"]
                    ):
                        best_c_rec = rec
                if delta == 0.0:
                    print(f"[EXH {tag} d=0] exit={proc.returncode} {proc.stdout.strip()}", flush=True)
            if best_c_rec is not None:
                if best_c_rec["delta"] != 0.0:
                    print(
                        f"[CENTERED {best_c_rec['tag']}] passed={best_c_rec['passed']} failed={best_c_rec['n_failed']} "
                        f"Q={best_c_rec['Q']} toff={best_c_rec['toffolis']} Q*C={best_c_rec['Q_times_C']:.1f} "
                        f"speedup={best_c_rec['speedup']:.4f}x margin={best_c_rec['min_margin']:.3e}",
                        flush=True,
                    )
                results.append(best_c_rec)

    passing = [r for r in results if r.get("passed") is True and r.get("n_failed") == 0]
    passing.sort(key=lambda r: float(r["Q_times_C"]))

    champ_curr = ROOT / "qcc_apex" / "kernels" / "invsqrt_v42_exhaustive_champ.kmx"
    base_qc = 172653.276
    summary = {
        "max_x": args.max_x,
        "v42_exhaustive_Q_times_C": base_qc,
        "v42_exhaustive_speedup": 12.028583,
        "candidates": results,
        "best": passing[0] if passing else None,
        "promoted": False,
        "champ_kmx": str(champ_curr),
        "elapsed_sec": round(time.time() - t0, 3),
    }

    if passing and float(passing[0]["Q_times_C"]) < base_qc - 1e-3:
        best = passing[0]
        new_kmx = ROOT / "qcc_apex" / "kernels" / "invsqrt_v43_official_champ.kmx"
        shutil.copy2(best["cand_kmx"], new_kmx)
        ver_json = art_dir / "_v43_champ_verify.json"
        p_ex = subprocess.run(
            [str(verifier_bin), str(new_kmx), "--max-x", str(args.max_x), "--threads", "8", "--json", str(ver_json)],
            cwd=str(ROOT), capture_output=True, text=True,
        )
        p_hal = subprocess.run([str(tri_hal_bin), str(new_kmx)], cwd=str(ROOT), capture_output=True, text=True)
        p_v46 = subprocess.run([str(kmx_v46_bin), str(new_kmx)], cwd=str(ROOT), capture_output=True, text=True)
        print(f"[PROMOTE V43 EXH] exit={p_ex.returncode} {p_ex.stdout.strip()}", flush=True)
        print(f"[PROMOTE V43 HAL] exit={p_hal.returncode} {p_hal.stdout.strip()}", flush=True)
        print(f"[PROMOTE V43 V46] exit={p_v46.returncode} {p_v46.stdout.strip()}", flush=True)
        if p_ex.returncode == 0 and p_hal.returncode == 0 and p_v46.returncode == 0:
            summary["promoted"] = True
            summary["champ_kmx"] = str(new_kmx)
        else:
            new_kmx.unlink(missing_ok=True)
            raise RuntimeError("Promoted v43 failed C verification")
    else:
        print("\n[KEEP V42 EXHAUSTIVE CHAMP] No candidate strictly beat 172,653.3 (12.0286x).", flush=True)

    rep_path = ROOT / "iterations" / "v64_invsqrt_champ.json"
    rep_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
