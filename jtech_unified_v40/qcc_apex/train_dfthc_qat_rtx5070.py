#!/usr/bin/env python3
"""
RTX 5070 (sm_120) JAX Quantization-Aware Trainer (QAT) for DFTHC-SOS (FeMoCo).

Key architectural findings encoded from bit-exact sandbox falsification:
  1. Frozen brot rounding (12 -> 11) adds +23.7..47.9 mHa (> 20 mHa cap), so
     quantization MUST be trained end-to-end with Straight-Through Estimation (STE).
  2. Deep co-activation MST Givens trees (depth > 15) worsen quantization drift
     vs Google's balanced depth-7 binary tree (30.5 mHa vs 23.7 mHa at brot=11).
     We preserve the balanced depth-7 binary tree topology and vectorize all
     disjoint edges per depth level for fast GPU execution.
  3. Directly optimizes the exact competition objective:
       score_proxy = lambda_eff * T_total * Q_total
     subject to smooth barriers on:
       error_1 <= 0.020, error_2 <= 0.020, Lambda > 49.0, E_gap > 3.914898
     using fixed baseline symmetry shifts (S, beta_1) from FeMoCo76o113e.fixed_shifts.npz.

Usage on WBeast (WSL2 Ubuntu-24.04, RTX 5070 sm_120, jax==0.12.1):
  python train_dfthc_qat_rtx5070.py \\
    --fcidump ../QUANTUM_COMPETITION_DATA/google-verifiable-quantum-circuit-compilation/verifiers/dfthcsos/FeMoCo76o113e.fcidump \\
    --fixed-shifts ../QUANTUM_COMPETITION_DATA/google-verifiable-quantum-circuit-compilation/verifiers/dfthcsos/FeMoCo76o113e.fixed_shifts.npz \\
    --init-npz ../QUANTUM_COMPETITION_DATA/google-verifiable-quantum-circuit-compilation/sample_submission/dfthcsos/submission.npz \\
    --target-brot 8 --target-r 52 --target-b 44 --target-c 44 \\
    --steps 4000 --lr 2e-3 --out-npz artifacts/dfthcsos_qat_b8_r52.npz

Dry-run / CPU parity self-test (runs without JAX or FCIDUMP):
  python train_dfthc_qat_rtx5070.py --self-test \\
    --init-npz <path/to/submission.npz>
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from typing import List, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Balanced depth-level scheduler for Givens tree_edges (vectorizes 75 -> 7 levels)
# ---------------------------------------------------------------------------

def schedule_tree_levels(tree_edges: np.ndarray) -> List[List[Tuple[int, int, int]]]:
    """Group ordered Givens edges into parallel non-overlapping depth levels.

    Preserves exact mathematical equivalence with sequential application of
    `tree_edges` (from dfthc_math.reconstruct_u_vectors) while reducing GPU
    sequential steps from N-1=75 down to tree depth (~7).
    """
    edges = np.asarray(tree_edges, dtype=np.int64)
    levels: List[List[Tuple[int, int, int]]] = []
    # Track the latest level index that touched each orbital index.
    last_touch = {}
    for idx, (p, c) in enumerate(edges):
        p_i, c_i = int(p), int(c)
        lvl = max(last_touch.get(p_i, -1), last_touch.get(c_i, -1)) + 1
        while len(levels) <= lvl:
            levels.append([])
        levels[lvl].append((idx, p_i, c_i))
        last_touch[p_i] = lvl
        last_touch[c_i] = lvl
    return levels


def reconstruct_u_numpy_leveled(theta_over_pi: np.ndarray, tree_edges: np.ndarray) -> np.ndarray:
    """Bit-exact NumPy leveled Givens reconstruction matching dfthc_math.reconstruct_u_vectors."""
    angles = np.asarray(theta_over_pi, dtype=np.float64)
    edges = np.asarray(tree_edges, dtype=np.int64)
    num_vectors, num_angles = angles.shape
    vectors = np.zeros((num_vectors, num_angles + 1), dtype=np.float64)
    vectors[:, 0] = 1.0
    for lvl in schedule_tree_levels(edges):
        idxs = np.array([e[0] for e in lvl], dtype=np.int64)
        ps = np.array([e[1] for e in lvl], dtype=np.int64)
        cs = np.array([e[2] for e in lvl], dtype=np.int64)
        th = np.pi * angles[:, idxs]
        co = np.cos(th)
        si = np.sin(th)
        pv = vectors[:, ps].copy()
        cv = vectors[:, cs].copy()
        vectors[:, ps] = co * pv - si * cv
        vectors[:, cs] = si * pv + co * cv
    return vectors


def compress_init_factors(
    init_npz: str,
    target_r: int | None,
    target_b: int | None,
    target_c: int | None,
    init_brot: int = 12,
) -> dict:
    """Load baseline submission.npz and optionally SVD-prune (R, B, C) for warm start."""
    d = np.load(init_npz, allow_pickle=False)
    W_w = np.asarray(d["W"], dtype=np.float64)          # (R, B, C) -> w_b_rho_c
    H2_I = np.asarray(d["H2_I"], dtype=np.float64)      # (R, C)    -> W_rho_c
    angle_words = np.asarray(d["angle_words"], dtype=np.int64)  # (N + R*B, N-1)
    tree_edges = np.asarray(d["tree_edges"], dtype=np.int64)    # (N-1, 2)

    R0, B0, C0 = W_w.shape
    N = tree_edges.shape[0] + 1
    assert angle_words.shape == (N + R0 * B0, N - 1)

    theta_all = angle_words.astype(np.float64) / float(1 << (init_brot - 1))
    theta_1b = theta_all[:N]
    theta_2b = theta_all[N:].reshape(R0, B0, N - 1)

    R = min(target_r or R0, R0)
    B = min(target_b or B0, B0)
    C = min(target_c or C0, C0)

    # Energy-ranked pruning of R slices, B bases, and C copies.
    r_energy = np.sum(W_w**2, axis=(1, 2)) + np.sum(H2_I**2, axis=1)
    r_keep = np.sort(np.argsort(-r_energy)[:R])

    W_sub = W_w[r_keep]
    H2_sub = H2_I[r_keep]
    th2_sub = theta_2b[r_keep]

    # Per-slice top-B basis rows and top-C copies by L2 weight.
    W_out = np.zeros((R, B, C), dtype=np.float64)
    H2_out = np.zeros((R, C), dtype=np.float64)
    th2_out = np.zeros((R, B, N - 1), dtype=np.float64)
    for r in range(R):
        b_energy = np.sum(W_sub[r] ** 2, axis=1)
        b_keep = np.sort(np.argsort(-b_energy)[:B])
        c_energy = np.sum(W_sub[r, b_keep, :] ** 2, axis=0) + H2_sub[r] ** 2
        c_keep = np.sort(np.argsort(-c_energy)[:C])
        W_out[r] = W_sub[r][np.ix_(b_keep, c_keep)]
        H2_out[r] = H2_sub[r, c_keep]
        th2_out[r] = th2_sub[r, b_keep]

    theta_init = np.concatenate([theta_1b, th2_out.reshape(R * B, N - 1)], axis=0)
    return {
        "theta_init": theta_init,
        "w_b_rho_c": W_out,
        "W_rho_c": H2_out,
        "tree_edges": tree_edges,
        "H1_I": d["H1_I"],
        "Hsym_lower": d["Hsym_lower"],
        "R": R,
        "B": B,
        "C": C,
        "N": N,
    }


def run_jax_qat_training(args: argparse.Namespace) -> None:
    """Full RTX 5070 JAX QAT optimization loop with STE Givens quantization."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", bool(args.fp64))
    print(f"[JAX] Devices: {jax.devices()} | fp64={args.fp64}")

    # Import official verifier reference loader if available on PYTHONPATH.
    sys.path.insert(0, os.path.dirname(os.path.abspath(args.fixed_shifts)))
    from scoreinfra.reference import load_fcidump  # type: ignore
    from scoreinfra import dfthc_math  # type: ignore

    ref = load_fcidump(args.fcidump)
    fs = np.load(args.fixed_shifts, allow_pickle=False)
    S_np = np.asarray(fs["S"], dtype=np.float64)
    beta_1 = float(fs["beta_1"])
    eta = int(fs["electrons"])
    ecore = float(ref["ecore"])
    # Official FeMoCo energy_upper from reference.py
    from scoreinfra.reference import FEMOCO_ENERGY_UPPER  # type: ignore
    energy_upper = float(FEMOCO_ENERGY_UPPER)

    oei_np = np.asarray(ref["oei"], dtype=np.float64)
    tei_np = np.asarray(ref["tei"], dtype=np.float64)
    N = oei_np.shape[0]
    h1_thc_np = oei_np - 0.5 * np.einsum("prrq->pq", tei_np)

    # Pre-shift target two-body tensor once on host/GPU:
    # target_h2 = tei + 0.5*(S tensor I + I tensor S)
    target_h2_np = tei_np.copy()
    diag = np.arange(N)
    target_h2_np[:, :, diag, diag] += 0.5 * S_np[:, :, None]
    target_h2_np[diag, diag, :, :] += 0.5 * S_np[None, :, :]

    init = compress_init_factors(
        args.init_npz, args.target_r, args.target_b, args.target_c, init_brot=args.init_brot
    )
    R, B, C = init["R"], init["B"], init["C"]
    tree_edges = init["tree_edges"]
    levels = schedule_tree_levels(tree_edges)
    print(f"[INIT] N={N}, R={R}, B={B}, C={C}, A={N+R*B}, target_brot={args.target_brot}, tree_levels={len(levels)}")

    dtype = jnp.float64 if args.fp64 else jnp.float32
    target_h2 = jnp.asarray(target_h2_np, dtype=dtype)
    h1_thc = jnp.asarray(h1_thc_np, dtype=dtype)
    S_j = jnp.asarray(S_np, dtype=dtype)
    eye_N = jnp.eye(N, dtype=dtype)

    level_arrays = [
        (
            jnp.array([e[0] for e in lvl], dtype=jnp.int32),
            jnp.array([e[1] for e in lvl], dtype=jnp.int32),
            jnp.array([e[2] for e in lvl], dtype=jnp.int32),
        )
        for lvl in levels
    ]

    scale = float(1 << (args.target_brot - 1))
    mod_val = float(1 << args.target_brot)

    def reconstruct_u_jax(theta_over_pi):
        A = theta_over_pi.shape[0]
        v = jnp.zeros((A, N), dtype=dtype).at[:, 0].set(1.0)
        for idxs, ps, cs in level_arrays:
            th = jnp.pi * theta_over_pi[:, idxs]
            co = jnp.cos(th)
            si = jnp.sin(th)
            pv = v[:, ps]
            cv = v[:, cs]
            v = v.at[:, ps].set(co * pv - si * cv)
            v = v.at[:, cs].set(si * pv + co * cv)
        return v

    def ste_quantize_theta(theta):
        q_words = jnp.mod(jnp.round(theta * scale), mod_val)
        theta_q = q_words / scale
        return theta + jax.lax.stop_gradient(theta_q - theta)

    def compute_metrics(params):
        theta, w_brc, W_rc = params
        theta_ste = ste_quantize_theta(theta)
        u_all = reconstruct_u_jax(theta_ste)
        u_all = u_all / jnp.linalg.norm(u_all, axis=1, keepdims=True)
        u_1b = u_all[:N]
        u_2b = u_all[N:].reshape(R, B, N)

        # X_{rc,pq} = sum_b w_{rbc} u_{rbp} u_{rbq}
        X_rc = jnp.einsum("rbc,rbp,rbq->rcpq", w_brc, u_2b, u_2b)
        X_rc = 0.5 * (X_rc + jnp.swapaxes(X_rc, -1, -2))

        # Two-body error_2
        h2_rec = jnp.einsum("rcpq,rcrs->pqrs", X_rc, X_rc)
        error_2 = jnp.linalg.norm((h2_rec - target_h2).ravel())

        # One-body h1_prime and spectral quantities
        h1_prime = h1_thc - 0.5 * eta * S_j + beta_1 * eye_N - jnp.einsum("rc,rcpq->pq", W_rc, X_rc)
        evals, evecs = jnp.linalg.eigh(h1_prime)
        # Differentiable soft-matched one-body error proxy (exact when u_1b aligns with evecs)
        overlaps = jnp.abs(u_1b @ evecs)
        best_j = jnp.argmax(overlaps, axis=1)
        matched_evals = evals[best_j]
        h1_prime_rec = jnp.einsum("j,jp,jq->pq", matched_evals, u_1b, u_1b)
        error_1 = jnp.linalg.norm((h1_prime_rec - h1_prime).ravel())

        # Lambda, E_SOS, E_gap, lambda_eff
        lambda_h1 = jnp.sum(jnp.abs(evals))
        w_l1 = jnp.sum(jnp.abs(w_brc), axis=1)  # (R, C)
        lambda_h2 = 0.25 * jnp.sum((w_l1 + jnp.abs(W_rc)) ** 2)
        Lambda = lambda_h1 + lambda_h2
        E_SOS = ecore - eta * beta_1 - (lambda_h1 - jnp.sum(evals)) - 0.5 * jnp.sum(W_rc**2)
        E_gap = energy_upper - E_SOS
        rad = jnp.maximum(E_gap * (2.0 * Lambda - E_gap), 1e-6)
        lambda_eff = jnp.sqrt(rad)
        return error_1, error_2, Lambda, E_gap, lambda_eff

    def loss_fn(params):
        e1, e2, Lam, Egap, leff = compute_metrics(params)
        # Hard-margin quadratic barriers slightly inside official caps (0.0185 < 0.020)
        p_e1 = args.w_err * jnp.maximum(e1 - 0.0180, 0.0) ** 2 + 10.0 * e1**2
        p_e2 = args.w_err * jnp.maximum(e2 - 0.0180, 0.0) ** 2 + 10.0 * e2**2
        p_lam = 1e4 * jnp.maximum(49.25 - Lam, 0.0) ** 2
        p_gap = 1e4 * jnp.maximum(3.93 - Egap, 0.0) ** 2
        return leff + p_e1 + p_e2 + p_lam + p_gap

    val_and_grad = jax.jit(jax.value_and_grad(loss_fn))
    metrics_jit = jax.jit(compute_metrics)

    # Pure-JAX AdamW (zero external optimizer dependency required)
    params = (
        jnp.asarray(init["theta_init"], dtype=dtype),
        jnp.asarray(init["w_b_rho_c"], dtype=dtype),
        jnp.asarray(init["W_rho_c"], dtype=dtype),
    )
    m = tuple(jnp.zeros_like(p) for p in params)
    v = tuple(jnp.zeros_like(p) for p in params)
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    t0 = time.perf_counter()
    for step in range(1, args.steps + 1):
        loss_val, grads = val_and_grad(params)
        lr = args.lr * 0.5 * (1.0 + math.cos(math.pi * step / args.steps))
        m = tuple(beta1 * mi + (1.0 - beta1) * gi for mi, gi in zip(m, grads))
        v = tuple(beta2 * vi + (1.0 - beta2) * (gi * gi) for vi, gi in zip(v, grads))
        mh = tuple(mi / (1.0 - beta1**step) for mi in m)
        vh = tuple(vi / (1.0 - beta2**step) for vi in v)
        params = tuple(pi - lr * mhi / (jnp.sqrt(vhi) + eps) for pi, mhi, vhi in zip(params, mh, vh))

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            e1, e2, Lam, Egap, leff = [float(x) for x in metrics_jit(params)]
            dt = time.perf_counter() - t0
            ok = (e1 <= 0.020) and (e2 <= 0.020) and (Lam > 49.0) and (Egap > 3.914898)
            print(
                f"step={step:5d} ({dt:6.1f}s) loss={float(loss_val):.4f} "
                f"e1={e1:.5f} e2={e2:.5f} Lam={Lam:.3f} Egap={Egap:.4f} leff={leff:.4f} PASS={ok}"
            )

    # Export canonical allow_pickle=False submission.npz and verify with official dfthc_math
    theta_fin = np.asarray(params[0], dtype=np.float64)
    w_fin = np.asarray(params[1], dtype=np.float32)
    W_fin = np.asarray(params[2], dtype=np.float32)
    angle_words_fin = np.mod(np.round(theta_fin * scale).astype(np.int64), int(mod_val))
    u_fin = reconstruct_u_numpy_leveled(angle_words_fin / scale, tree_edges)
    u_2b_fin = u_fin[N:].reshape(R, B, N).astype(np.float32)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_npz)), exist_ok=True)
    np.savez(
        args.out_npz,
        H1_I=init["H1_I"],
        H2_I=W_fin,
        Hsym_lower=init["Hsym_lower"],
        U=u_2b_fin,
        W=w_fin,
        angle_words=angle_words_fin,
        tree_edges=tree_edges,
    )
    exact = dfthc_math.evaluate_dfthc_angle_words(
        angle_words_fin, tree_edges, args.target_brot, w_fin, W_fin, S_np, beta_1, ref, energy_upper=energy_upper
    )
    print(f"[EXPORT] Saved {args.out_npz}")
    print(f"[OFFICIAL dfthc_math] {exact}")


def run_self_test(init_npz: str) -> None:
    """CPU bit-exact parity test of leveled Givens reconstruction vs sequential dfthc_math."""
    d = np.load(init_npz, allow_pickle=False)
    words = np.asarray(d["angle_words"], dtype=np.int64)
    edges = np.asarray(d["tree_edges"], dtype=np.int64)
    theta = words.astype(np.float64) / float(1 << 11)

    levels = schedule_tree_levels(edges)
    # Sequential reference (exact copy of dfthc_math.reconstruct_u_vectors)
    t0 = time.perf_counter()
    v_seq = np.zeros((theta.shape[0], edges.shape[0] + 1), dtype=np.float64)
    v_seq[:, 0] = 1.0
    for idx, (p, c) in enumerate(edges):
        pv = v_seq[:, p].copy()
        cv = v_seq[:, c].copy()
        th = np.pi * theta[:, idx]
        co, si = np.cos(th), np.sin(th)
        v_seq[:, p] = co * pv - si * cv
        v_seq[:, c] = si * pv + co * cv
    t_seq = (time.perf_counter() - t0) * 1e3

    t1 = time.perf_counter()
    v_lvl = reconstruct_u_numpy_leveled(theta, edges)
    t_lvl = (time.perf_counter() - t1) * 1e3

    max_diff = float(np.max(np.abs(v_seq - v_lvl)))
    max_norm_err = float(np.max(np.abs(np.linalg.norm(v_lvl, axis=1) - 1.0)))
    comp = compress_init_factors(init_npz, target_r=52, target_b=44, target_c=44)
    print(
        f"[SELF-TEST] A={theta.shape[0]} edges={edges.shape[0]} -> {len(levels)} parallel levels "
        f"(sizes={[len(l) for l in levels]})"
    )
    print(f"[SELF-TEST] seq={t_seq:.2f}ms leveled={t_lvl:.2f}ms max_diff={max_diff:.3e} norm_err={max_norm_err:.3e}")
    print(
        f"[SELF-TEST] Warm-start compression (65,60,60) -> ({comp['R']},{comp['B']},{comp['C']}), "
        f"A={comp['theta_init'].shape[0]}"
    )
    assert max_diff == 0.0, f"Leveled reconstruction mismatch: {max_diff}"
    print("[SELF-TEST] PASS (bit-exact 0.000e+00 drift)")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--fcidump", default="")
    p.add_argument("--fixed-shifts", default="")
    p.add_argument("--init-npz", required=True)
    p.add_argument("--init-brot", type=int, default=12)
    p.add_argument("--target-brot", type=int, default=8)
    p.add_argument("--target-r", type=int, default=52)
    p.add_argument("--target-b", type=int, default=44)
    p.add_argument("--target-c", type=int, default=44)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--w-err", type=float, default=2e5)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--fp64", action="store_true")
    p.add_argument("--out-npz", default="artifacts/dfthcsos_qat_out.npz")
    args = p.parse_args()
    if args.self_test:
        run_self_test(args.init_npz)
    else:
        run_jax_qat_training(args)


if __name__ == "__main__":
    main()
