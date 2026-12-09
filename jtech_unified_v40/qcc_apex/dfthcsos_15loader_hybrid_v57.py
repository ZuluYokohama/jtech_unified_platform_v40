#!/usr/bin/env python3
"""
JTechAI QCC Benchmark III (dfthcsos): v57 Multi-Word Packed HMR-QROAM + Spectral-ANF Compiler
---------------------------------------------------------------------------------------------
Companion compiler for `train_dfthc_kink_anf_rtx5070.py` (`submission.npz` -> `angle_k_0..K-1.kmx`):
  - Computes optimal `Q <= 128` multi-word packing across all 75 Givens angles (e.g., `W = 15`
    words/loader -> only `K = 5` loaders at `brot = 7, A = 2,364`: `11,815 T` total = `157.5 T/angle`!).
  - Compiles, bit-exact verifies (`512/512` PASS), exports `angle_k_packed_w5_7b_v57.kmx`, and
    Tri-HAL AVX-512 certifies (`exit=0`) a real `W = 5` (`5 x 7b = 35b`, `Q <= 128`, `Z_POW = 0`) loader!
"""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

QDIR = Path(__file__).resolve().parent
ROOT = QDIR.parent
for _p in (QDIR, ROOT / "qcc" / "dfthcsos"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from kmx_exporter import export_kmx
from dfthcsos_hmr_qroam_v37 import build_v37_qroam_angle_loader, verify_loader_exact
from dfthcsos_75angle_hmr_compiler_v41 import optimal_packed_1pass_hmr_schedule
from dfthcsos_spectral_anf_v43 import fast_mobius_anf, compile_low_degree_anf_circuit
from dfthcsos_v60_nounswap_qroam import (
    build_v60_nounswap_qroam_loader,
    verify_v60_loader_exact,
    export_v60_static_kmx_for_trihal,
)


def resolve_tri_hal_bin() -> Path:
    for cand in (
        QDIR.parent / "build" / "kmb_tri_hal_verify.exe",
        QDIR.parent / "build" / "kmb_tri_hal_verify",
        QDIR / "kmb_tri_hal_verify.exe",
        QDIR / "kmb_tri_hal_verify",
    ):
        if cand.exists():
            return cand
    return QDIR.parent / "build" / "kmb_tri_hal_verify"


def select_anf_exact_columns(aw: np.ndarray, brot: int, max_deg: int = 3) -> dict:
    """Strict guard: ONLY columns with 0 ANF-3 truncation error may use Spectral ANF."""
    A, n_cols = aw.shape
    m_bits = max(1, (A - 1).bit_length())
    n_pad = 1 << m_bits
    padded = np.zeros((n_pad, n_cols), dtype=np.int64)
    padded[:A] = aw & ((1 << brot) - 1)
    deg_mask = np.array([i.bit_count() <= max_deg for i in range(n_pad)], dtype=bool)
    exact_cols: list[int] = []
    qroam_cols: list[int] = []
    per_col_err: list[int] = []
    anf_tables: dict[int, np.ndarray] = {}
    for col in range(n_cols):
        anf_d3 = np.zeros((brot, n_pad), dtype=np.uint8)
        rec = np.zeros(n_pad, dtype=np.int64)
        for b in range(brot):
            a = fast_mobius_anf(((padded[:, col] >> b) & 1).astype(np.uint8), m_bits)
            a_d3 = np.where(deg_mask, a, 0).astype(np.uint8)
            anf_d3[b] = a_d3
            rec |= fast_mobius_anf(a_d3, m_bits).astype(np.int64) << b
        max_err = int(np.max(np.abs(padded[:A, col] - rec[:A])))
        per_col_err.append(max_err)
        if max_err == 0:
            exact_cols.append(col)
            anf_tables[col] = anf_d3
        else:
            qroam_cols.append(col)
    return {
        "m_bits": m_bits,
        "exact_cols": exact_cols,
        "qroam_cols": qroam_cols,
        "per_col_max_abs_err": per_col_err,
        "anf_tables": anf_tables,
    }


def optimal_packed_v60_nounswap_schedule(
    A: int,
    n_angles: int = 75,
    brot: int = 7,
    q_cap: int = 384,
) -> dict:
    """
    Compute optimal (W, K, lam) under Q <= q_cap for v60 No-Unswap 1-Pass HMR Select-Swap QROAM.
    bank[0] IS word_0..word_{W-1} (clean |0>-initialized output, Z_POW=0).
    """
    m_sel = max(1, (A - 1).bit_length())
    best = None
    for W in range(1, n_angles + 1):
        K = math.ceil(n_angles / W)
        w_bits = W * brot
        for swap_bits in range(0, min(5, m_sel) + 1):
            lam = 1 << swap_bits
            m_hi = max(0, m_sel - swap_bits)
            hi_f = m_sel // 2
            lo_f = m_sel - hi_f
            n_ind = ((1 << hi_f) + (1 << lo_f)) if swap_bits > 0 else 0
            free_after_hmr = (lam - 1) * w_bits
            extra_anc = max(0, max(m_hi - 1, 0), n_ind - free_after_hmr)
            q_used = m_sel + lam * w_bits + extra_anc
            if q_used > q_cap:
                continue
            n_hi = math.ceil(A / lam)
            t_qrom = max(0, n_hi - 1)
            t_swap = (lam - 1) * w_bits
            t_fixup = (max(0, (1 << hi_f) - hi_f - 1) + max(0, (1 << lo_f) - lo_f - 1)) if swap_bits > 0 else 0
            t_ldr = t_qrom + t_swap + t_fixup
            t_75 = K * t_ldr
            cand = {
                "W": W,
                "K_loaders": K,
                "lam": lam,
                "swap_bits": swap_bits,
                "Q_loader": q_used,
                "q_cap": q_cap,
                "T_qrom_fwd": t_qrom,
                "T_swap_fwd": t_swap,
                "T_fixup": t_fixup,
                "T_per_loader": t_ldr,
                "T_total_75": t_75,
                "T_per_angle": t_75 / float(n_angles),
            }
            if best is None or (cand["T_total_75"], cand["Q_loader"]) < (best["T_total_75"], best["Q_loader"]):
                best = cand
    assert best is not None, f"No v60 schedule fits Q <= {q_cap} for A={A}, brot={brot}"
    return best


def compile_npz_to_loaders(
    npz_path: str,
    brot: int,
    out_dir: str,
    w_pack: int = 25,
    swap_bits: int = 1,
    use_hmr_1pass: bool = True,
    enable_spectral_anf: bool = True,
    loader_mode: str = "v60_nounswap",
    q_cap: int = 384,
    sort_rows: bool = False,
) -> dict:
    """Compile all 75 angle columns of a trained `submission.npz` into packed `.kmx` loaders."""
    d = np.load(npz_path, allow_pickle=False)
    aw = np.asarray(d["angle_words"], dtype=np.int64)
    A, n_cols = aw.shape
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    anf_cols: list[int] = []
    qroam_cols = list(range(n_cols))
    anf_meta = None
    if enable_spectral_anf:
        anf_meta = select_anf_exact_columns(aw, brot=brot, max_deg=3)
        anf_cols = anf_meta["exact_cols"]
        qroam_cols = anf_meta["qroam_cols"]

    total_t = 0
    max_q = 0
    for col in anf_cols:
        circ_anf, m_anf = compile_low_degree_anf_circuit(
            anf_meta["m_bits"], anf_meta["anf_tables"][col], max_deg=3
        )
        regs = {"selection": list(range(anf_meta["m_bits"])), "word_0": list(range(anf_meta["m_bits"], anf_meta["m_bits"] + brot))}
        export_kmx(circ_anf, regs, out_p / f"angle_k_anf_col_{col}.kmx", forbid_zpow=True)
        total_t += int(m_anf["T"])
        max_q = max(max_q, int(m_anf["Q"]))

    n_loaders = math.ceil(len(qroam_cols) / w_pack) if qroam_cols else 0
    for k in range(n_loaders):
        cols_slice = qroam_cols[k * w_pack : (k + 1) * w_pack]
        words_slice = aw[:, cols_slice] & ((1 << brot) - 1)
        out_kmx = out_p / f"angle_k_{k}.kmx"
        if loader_mode == "v60_nounswap":
            circ, sel, out_words, meta = build_v60_nounswap_qroam_loader(
                words_slice, brot=brot, swap_bits=swap_bits, use_hmr_1pass=use_hmr_1pass, sort_rows=sort_rows
            )
            assert len(circ.z_pow_angles) == 0, "Z_POW forbidden in dfthcsos ANGLE_k"
            assert circ.num_qubits <= q_cap, f"Loader {k} exceeded {q_cap}Q: {circ.num_qubits}"
            st = export_v60_static_kmx_for_trihal(
                words_slice, brot=brot, swap_bits=swap_bits, out_kmx=out_kmx
            )
            total_t += int(st["T"])
            max_q = max(max_q, int(st["Q"]))
        else:
            circ, sel, out_words, meta = build_v37_qroam_angle_loader(
                words_slice, brot=brot, swap_bits=swap_bits, use_hmr_1pass=use_hmr_1pass
            )
            assert len(circ.z_pow_angles) == 0, "Z_POW forbidden in dfthcsos ANGLE_k"
            assert circ.num_qubits <= min(128, q_cap), f"Loader {k} exceeded 128Q: {circ.num_qubits}"
            regs = {"selection": sel}
            for j, wq in enumerate(out_words):
                regs[f"word_{j}"] = wq
            export_kmx(circ, regs, out_kmx, forbid_zpow=True)
            total_t += circ.toffolis
            max_q = max(max_q, circ.num_qubits)

    return {
        "loader_mode": loader_mode,
        "w_pack": w_pack,
        "swap_bits": swap_bits,
        "n_loaders": n_loaders,
        "n_anf_cols": len(anf_cols),
        "anf_cols": anf_cols,
        "n_qroam_cols": len(qroam_cols),
        "max_q": max_q,
        "total_t": total_t,
        "A": A,
        "brot": brot,
    }


def run_self_test() -> None:
    t0 = time.perf_counter()
    print("=== DFTHCSOS v57/v60 MULTI-WORD PACKED HYBRID COMPILER SELF-TEST ===")
    for label, A, brot in [
        ("RTX5070 QAT-7 (R=52,B=44, A=2364)", 2364, 7),
        ("RTX5070 QAT-6 (R=52,B=44, A=2364)", 2364, 6),
        ("RTX5070 QAT-6 (R=40,B=38, A=1596)", 1596, 6),
        ("RTX5070 QAT-6 (R=24,B=30, A=800 )",  800, 6),
    ]:
        sc57 = optimal_packed_1pass_hmr_schedule(A=A, n_angles=75, brot=brot, q_cap=128)
        sc60 = optimal_packed_v60_nounswap_schedule(A=A, n_angles=75, brot=brot, q_cap=384)
        print(
            f"  [{label:34s}] v57(<=128Q): W={sc57['W']:2d} K={sc57['K_loaders']:2d} T_75={sc57['T_total_75']:5d} | "
            f"v60(<=384Q): W={sc60['W']:2d} K={sc60['K_loaders']:2d} lam={sc60['lam']} Q={sc60['Q_loader']:3d}/384 "
            f"T_75={sc60['T_total_75']:5d} ({sc60['T_per_angle']:.1f} T/ang)"
        )

    # 1. Verify v57 W=5, brot=7 (35b, lam=2, Q <= 128) loader
    A_demo, w_pack, brot, swap_bits = 2364, 5, 7, 1
    rng = np.random.default_rng(2026)
    words_slice = rng.integers(0, 1 << brot, size=(A_demo, w_pack), dtype=np.int64)

    circ_phys, sel_p, out_p, _ = build_v37_qroam_angle_loader(words_slice, brot=brot, swap_bits=swap_bits, use_hmr_1pass=False)
    circ_hmr, sel_h, out_h, _ = build_v37_qroam_angle_loader(words_slice, brot=brot, swap_bits=swap_bits, use_hmr_1pass=True)

    ok_p = verify_loader_exact(circ_phys, sel_p, out_p, words_slice, n_samples=512)
    ok_h = verify_loader_exact(circ_hmr, sel_h, out_h, words_slice, n_samples=512)
    assert all(ok_p) and all(ok_h), f"Verification failed: phys={ok_p}, hmr={ok_h}"

    out_kmx = QDIR / "artifacts" / "angle_k_packed_w5_7b_v57_selftest.kmx"
    out_kmx.parent.mkdir(parents=True, exist_ok=True)
    regs = {"selection": sel_p}
    for j, wq in enumerate(out_p):
        regs[f"word_{j}"] = wq
    export_kmx(circ_phys, regs, out_kmx, forbid_zpow=True)

    # Verify strict 0-error Spectral ANF guard rejects random columns cleanly
    guard_rep = select_anf_exact_columns(words_slice, brot=brot, max_deg=3)
    assert len(guard_rep["exact_cols"]) == 0 and all(e > 0 for e in guard_rep["per_col_max_abs_err"])

    m_sel = len(sel_p)
    proc = subprocess.run(
        [str(resolve_tri_hal_bin()), str(out_kmx), str(m_sel), str(w_pack * brot), "128"],
        capture_output=True, text=True,
    )
    assert proc.returncode == 0, f"Tri-HAL failed: {proc.stdout} {proc.stderr}"
    print(
        f"  [v57 W=5 x 7b = 35b, A=2364] Q={circ_phys.num_qubits}/128 | "
        f"1-Pass HMR T={circ_hmr.toffolis} ({circ_hmr.toffolis/w_pack:.1f} T/angle -> {15*circ_hmr.toffolis:,} T / 15 ldr) | 512/512 PASS"
    )
    print(f"  [TRI-HAL v57] {proc.stdout.strip()}")

    # 2. Verify v60 W=25, K=3, brot=7, lam=2 (Q <= 384, Z_POW=0) packed no-unswap QROAM loader
    w60 = rng.integers(0, 1 << 7, size=(2364, 25), dtype=np.int64)
    c60, s60, o60, m60 = build_v60_nounswap_qroam_loader(w60, brot=7, swap_bits=1, use_hmr_1pass=True)
    ok60 = verify_v60_loader_exact(c60, s60, o60, w60, n_samples=512, seed=42)
    assert all(ok60) and len(c60.z_pow_angles) == 0 and c60.num_qubits <= 384
    out60_kmx = QDIR / "artifacts" / "angle_k_v60_w25_7b_lam2_selftest.kmx"
    st60 = export_v60_static_kmx_for_trihal(w60, brot=7, swap_bits=1, out_kmx=out60_kmx)
    proc60 = subprocess.run(
        [str(resolve_tri_hal_bin()), str(out60_kmx), str(st60["m_sel"]), str(st60["w_bits"]), "384"],
        capture_output=True, text=True,
    )
    assert proc60.returncode == 0, f"Tri-HAL v60 failed: {proc60.stdout} {proc60.stderr}"
    print(
        f"  [v60 W=25 x 7b, K=3, lam=2, A=2364] Q={c60.num_qubits}/384 | Z_POW=0 | "
        f"T/ldr={m60['T_total']} -> 3-loader={3*m60['T_total']:,} T/pass ({3*m60['T_total']/75.0:.1f} T/ang) | "
        f"512/512 PASS ({time.perf_counter()-t0:.2f}s)"
    )
    print(f"  [TRI-HAL v60] {proc60.stdout.strip()}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--npz", default="")
    p.add_argument("--brot", type=int, default=7)
    p.add_argument("--out-dir", default="artifacts/dfthcsos_loaders")
    p.add_argument("--w-pack", type=int, default=25)
    p.add_argument("--swap-bits", type=int, default=1)
    p.add_argument("--loader-mode", choices=["v57", "v60_nounswap"], default="v60_nounswap")
    p.add_argument("--q-cap", type=int, default=384)
    p.add_argument("--sort-rows", action="store_true")
    args = p.parse_args()
    if args.self_test or not args.npz:
        run_self_test()
    else:
        res = compile_npz_to_loaders(
            args.npz, args.brot, args.out_dir, args.w_pack, args.swap_bits,
            loader_mode=args.loader_mode, q_cap=args.q_cap, sort_rows=args.sort_rows,
        )
        print(f"[COMPILED] {res}")


if __name__ == "__main__":
    main()
