#!/usr/bin/env python3
"""
train_femoco_compact_rtx5070.py
-------------------------------
Standalone WBeast RTX 5070 (CUDA_VISIBLE_DEVICES=0) trainer wrapping the official starter kit
(`starter_kit/dfthc/train_df_thc_sga.py`) to converge compact `(R, B, C)` factorizations for
FeMoCo76o113e (`A = 76 + R*B <= 2048` -> `n_sel = 11`, cutting `ANGLE_k` QROM cost ~2x and
SpinFreeData_V1 heuristic costs ~2x while targeting `lambda_eff <= 35..45`).

Usage (on x86_64 GPU host with JAX + starter_kit + kickmix installed):
    CUDA_VISIBLE_DEVICES=0 python train_femoco_compact_rtx5070.py \
        --rank-r 40 --bases-b 48 --copies-c 40 --brot 11 --epochs 60000 --verify
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONTEST_BASE = ROOT / "kaggle-contest-data"
STARTER_DIR = CONTEST_BASE / "Verifiable Circuit Compilation Starter Kit" / "starter_kit"
VERIFIERS_DIR = CONTEST_BASE / "google-verifiable-quantum-circuit-compilation" / "verifiers"
DEFAULT_FCIDUMP = VERIFIERS_DIR / "dfthcsos" / "FeMoCo76o113e.fcidump"
DEFAULT_FIXED_SHIFTS = VERIFIERS_DIR / "dfthcsos" / "FeMoCo76o113e.fixed_shifts.npz"
DEFAULT_BASELINE_NPZ = (
    CONTEST_BASE
    / "google-verifiable-quantum-circuit-compilation"
    / "sample_submission"
    / "dfthcsos"
    / "submission.npz"
)


def make_pruned_init(baseline_npz: Path, out_npz: Path, r_k: int, b_k: int, c_k: int, seed: int = 42) -> Path:
    d = np.load(baseline_npz, allow_pickle=False)
    W = np.asarray(d["W"], dtype=np.float64)
    U = np.asarray(d["U"], dtype=np.float64)
    H2_I = np.asarray(d["H2_I"], dtype=np.float64)

    r0, b0, c0 = W.shape
    if r_k <= r0 and b_k <= b0 and c_k <= c0:
        r_idx = np.sort(np.argsort(-np.linalg.norm(W, axis=(1, 2)))[:r_k])
        b_idx = np.sort(np.argsort(-np.linalg.norm(W, axis=(0, 2)))[:b_k])
        c_idx = np.sort(np.argsort(-np.linalg.norm(W, axis=(0, 1)))[:c_k])
        U_new = U[np.ix_(r_idx, b_idx)].astype(np.float32)
        W_new = W[np.ix_(r_idx, b_idx, c_idx)].astype(np.float32)
        H2_new = H2_I[np.ix_(r_idx, c_idx)].astype(np.float32)
    else:
        rng = np.random.default_rng(seed)
        U_new = rng.normal(0.0, 0.1, size=(r_k, b_k, 76)).astype(np.float32)
        W_new = rng.normal(0.0, 0.05, size=(r_k, b_k, c_k)).astype(np.float32)
        H2_new = np.sum(W_new, axis=1).astype(np.float32)

    sh = np.load(DEFAULT_FIXED_SHIFTS, allow_pickle=False)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_npz,
        U=U_new,
        W=W_new,
        H2_I=H2_new,
        H1_I=np.asarray(sh["H1_I"], dtype=np.float32),
        Hsym_lower=np.asarray(sh["Hsym_lower"], dtype=np.float32),
        tree_edges=np.asarray(d["tree_edges"], dtype=np.int32),
    )
    return out_npz


def main() -> int:
    parser = argparse.ArgumentParser(description="RTX 5070 compact FeMoCo76o113e DFTHC-SOS trainer")
    parser.add_argument("--rank-r", type=int, default=40)
    parser.add_argument("--bases-b", type=int, default=48)
    parser.add_argument("--copies-c", type=int, default=40)
    parser.add_argument("--brot", type=int, default=11)
    parser.add_argument("--epochs", type=int, default=60000)
    parser.add_argument("--rho", type=float, default=0.002)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "qcc_apex" / "artifacts" / "rtx5070_femoco_compact")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    # Enforce single-GPU RTX 5070 lock & IEEE-754 x64 accuracy for JAX DFTHC
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ.setdefault("JAX_ENABLE_X64", "True")

    if not STARTER_DIR.is_dir():
        raise FileNotFoundError(f"Starter kit not found at {STARTER_DIR}")
    for p in (STARTER_DIR, VERIFIERS_DIR):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    init_npz = make_pruned_init(
        DEFAULT_BASELINE_NPZ,
        args.out_dir / f"init_R{args.rank_r}_B{args.bases_b}_C{args.copies_c}.npz",
        args.rank_r,
        args.bases_b,
        args.copies_c,
    )
    trained_npz = args.out_dir / f"trained_R{args.rank_r}_B{args.bases_b}_C{args.copies_c}.npz"

    try:
        from dfthc import load_integrals  # type: ignore
        from dfthc.train_df_thc_sga import Train  # type: ignore
        from starter.task1_factorization.solution_io import read_factorization, save_solution_npz  # type: ignore
    except ImportError as exc:
        print(f"[INFO] GPU training requires JAX + dfthc starter environment on WBeast: {exc}")
        print(f"[INFO] Emitted pruned initialization archive: {init_npz}")
        return 0

    ref = load_integrals.fci_from_fcidump(str(DEFAULT_FCIDUMP))
    params0 = read_factorization(str(init_npz))
    sh = np.load(DEFAULT_FIXED_SHIFTS, allow_pickle=False)
    frozen = {"H1_I": sh["H1_I"], "Hsym_lower": sh["Hsym_lower"]}

    print(
        f"[TRAIN] FeMoCo76o113e R={args.rank_r} B={args.bases_b} C={args.copies_c} "
        f"A={76 + args.rank_r * args.bases_b} epochs={args.epochs} rho={args.rho}"
    )
    params_best = Train(
        generating_set="Qaggle",
        method="DFTHC-SOS",
        epochs=args.epochs,
        learning_rate=args.lr,
        rho=args.rho,
        params=params0,
        ref=ref,
        frozen_params=frozen,
        solver="adam",
    )
    save_solution_npz(str(trained_npz), params_best)
    print(f"[SAVED] {trained_npz}")

    # Quantize & export Q<=128 ANGLE_k family + verify if requested
    sys.path.insert(0, str(ROOT / "qcc_apex"))
    from compile_dfthcsos_q128_champ import emit_qrom_angle_k_kmx, encode_givens_compensated, make_deltas  # type: ignore

    d_tr = np.load(trained_npz, allow_pickle=False)
    edges = np.load(DEFAULT_BASELINE_NPZ, allow_pickle=False)["tree_edges"]
    u_raw = np.asarray(d_tr["U"], dtype=np.float64)
    u_raw /= np.linalg.norm(u_raw, axis=2, keepdims=True)
    w_tr = np.asarray(d_tr["W"], dtype=np.float64)
    H2_tr = np.asarray(d_tr["H2_I"], dtype=np.float64)
    W_tr = H2_tr - np.sum(w_tr, axis=1)

    from dfthcsos.scoreinfra.dfthc_math import build_h1_prime, reconstruct_u_vectors, reconstruct_x  # type: ignore
    from dfthcsos.scoreinfra.reference import load_reference, check_fcidump  # type: ignore
    from dfthcsos.scoreinfra.dfthc_math import symmetric_from_lower  # type: ignore

    ref_v = load_reference(check_fcidump())
    S = np.asarray(symmetric_from_lower(sh["Hsym_lower"], 76), dtype=np.float64)
    beta_1 = float(sh["H1_I"]) - 0.5 * float(np.trace(S))

    w2 = encode_givens_compensated(u_raw.reshape(-1, 76), edges, args.brot)
    u2_rec = reconstruct_u_vectors(w2 / float(1 << (args.brot - 1)), edges).reshape(u_raw.shape)
    h1p = build_h1_prime(ref_v["h1_thc"], S, beta_1, ref_v["electrons"], W_tr, reconstruct_x(u2_rec, w_tr))
    _, vecs = np.linalg.eigh(h1p)
    w1 = encode_givens_compensated(vecs.T, edges, args.brot)
    angle_words = np.vstack([w1, w2])

    n_sel = (76 + args.rank_r * args.bases_b - 1).bit_length()
    J = (128 - (2 * n_sel - 1)) // args.brot
    deltas = make_deltas(angle_words, J)
    for k in range(deltas.shape[0]):
        emit_qrom_angle_k_kmx(deltas[k], args.brot, args.out_dir / f"angle_k_{k}.kmx", k)

    np.savez(
        args.out_dir / "submission.npz",
        U=np.ascontiguousarray(u2_rec, dtype="<f8"),
        W=np.ascontiguousarray(w_tr, dtype="<f8"),
        H2_I=np.ascontiguousarray(H2_tr, dtype="<f8"),
        H1_I=np.array(float(sh["H1_I"]), dtype="<f8"),
        Hsym_lower=np.ascontiguousarray(sh["Hsym_lower"], dtype="<f8"),
        tree_edges=np.ascontiguousarray(edges, dtype="<i4"),
    )

    if args.verify:
        cmd = [sys.executable, str(VERIFIERS_DIR / "dfthcsos" / "verify.py"), str(args.out_dir)]
        print("[RUN OFFICIAL VERIFIER]", " ".join(cmd))
        subprocess.run(cmd, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
