#!/usr/bin/env python3
"""
optimize_dfthcsos_femoco_v64.py
-------------------------------
Maximal Benchmark III (`dfthcsos`, FeMoCo76o113e, Q <= 128) optimizer & C11 verifier:
  1. Differential `dX` zero-cancellation L-BFGS-B: computes residual tensor
     `E0 = X0^T X0 - T_target` once (O(10^-4)) and optimizes `dP = P(w) - P(w0)`
     with full 16-digit float64 precision (includes analytic vs FD gradient gate < 1e-5).
  2. Alternating `(w, U, H2_I)` optimization + compensated Givens `encode_givens_compensated()`
     + exact `h1_prime(U_q, w_opt, W_rho_c)` eigenvector refit across `brot in {12, 11, 10}`.
  3. Iterative `(R, B, C)` rank pruning (`R: 65 -> 52 -> 42`, `B <= 60`, targeting `A <= 2048` / `n_sel=11`)
     evaluated strictly against official `FeMoCo76o113e.fcidump` (`error_1 <= 0.020`, `error_2 <= 0.020`,
     `Lambda > 49.0`, `E_gap > 3.914898`) and `SpinFreeData_V1` + `Q <= 128` QROM score.
  4. Emits winning `angle_k_0..angle_k_{K-1}.kmx` + clean `submission.npz`, verifies every circuit via
     `dfthcsos_angle_verify_bin.exe`, `kmb_tri_hal_verify.exe <kmx> <n_sel> <J*brot> 128`, and
     `kmx_verify_v46_bin.exe`, and saves `iterations/v64_dfthcsos_report.json`.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import time
import types
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
VERIFIERS_DIR = ROOT / "kaggle-contest-data" / "google-verifiable-quantum-circuit-compilation" / "verifiers"
SAMPLE_DFTHC_DIR = ROOT / "kaggle-contest-data" / "google-verifiable-quantum-circuit-compilation" / "sample_submission" / "dfthcsos"

if str(VERIFIERS_DIR) not in sys.path:
    sys.path.insert(0, str(VERIFIERS_DIR))

if "kickmix" not in sys.modules:
    _km = types.ModuleType("kickmix")
    _km.Circuit = type("Circuit", (), {})
    _km.q = type("q", (), {})
    _km.b = type("b", (), {})
    _km.array = lambda x: x
    sys.modules["kickmix"] = _km

from dfthcsos import verify as dfv  # type: ignore  # noqa: E402
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1  # type: ignore  # noqa: E402
from dfthcsos.scoreinfra.dfthc_math import (  # type: ignore  # noqa: E402
    build_h1_prime,
    evaluate_dfthc_angle_words,
    reconstruct_u_vectors,
    reconstruct_x,
)
from dfthcsos.scoreinfra.reference import (  # type: ignore  # noqa: E402
    ORBITALS,
    UPPER_ENERGY,
    check_fcidump,
    load_factorization,
    load_fixed_shifts,
    load_reference,
)

from compile_dfthcsos_q128_champ import (  # type: ignore  # noqa: E402
    _count_qrom_toffolis_only,
    emit_qrom_angle_k_kmx,
    encode_givens_compensated,
    make_deltas,
    precompute_tei_target,
    refit_w_to_u,
)


def diff_dx_setup(u_q: np.ndarray, w0: np.ndarray, T_mat: np.ndarray) -> dict:
    """Precompute exact residual `E0 = X0^T X0 - T_mat` once to eliminate float64 cancellation."""
    R, B, N = u_q.shape
    C = w0.shape[2]
    U_flat = u_q.reshape(R * B, N)
    K = (U_flat @ U_flat.T) ** 2
    U2 = (u_q[:, :, :, None] * u_q[:, :, None, :]).reshape(R, B, N * N)
    X0 = np.einsum("rbc,rbt->rct", w0, U2, optimize=True).reshape(R * C, N * N)
    E0 = X0.T @ X0 - T_mat
    e0_sq = float(np.sum(E0 * E0))
    VE0 = (U2.reshape(R * B, N * N) @ E0).reshape(R, B, N * N)
    B_E0 = np.matmul(U2, VE0.swapaxes(1, 2))
    P0 = np.matmul(w0, w0.swapaxes(1, 2))
    return {
        "R": R,
        "B": B,
        "C": C,
        "N": N,
        "U2": U2,
        "K": K,
        "E0": E0,
        "e0_sq": e0_sq,
        "B_E0": B_E0,
        "P0": P0,
    }


def make_diff_dx_objective(ctx: dict, W_rho_c: np.ndarray, lam_weight: float = 0.0, w_l2_reg: float = 0.0):
    R, B, C = ctx["R"], ctx["B"], ctx["C"]
    K = ctx["K"]
    e0_sq = ctx["e0_sq"]
    B_E0 = ctx["B_E0"]
    P0 = ctx["P0"]
    K_view = K.reshape(R, B, R, B).transpose(2, 0, 1, 3).reshape(R, R * B, B)
    K_rows = K.reshape(R, B, R * B)

    def fn(w_flat: np.ndarray) -> tuple[float, np.ndarray]:
        w = w_flat.reshape(R, B, C)
        dP = np.matmul(w, w.swapaxes(1, 2)) - P0
        KdP_view = np.matmul(K_view, dP)
        KdP = KdP_view.reshape(R, R, B, B).transpose(1, 2, 0, 3).reshape(R * B, R * B)
        err2_sq = e0_sq + 2.0 * float(np.sum(dP * B_E0)) + float(np.sum(KdP * KdP.T))
        G_P = 2.0 * (B_E0 + np.matmul(K_rows, KdP_view))
        grad_w = 2.0 * np.matmul(G_P, w)

        loss = err2_sq
        if lam_weight > 0.0:
            w_B = W_rho_c + np.sum(w, axis=1)
            l1_w = np.sum(np.sqrt(w * w + 1e-12), axis=1)
            s_rc = l1_w + np.sqrt(w_B * w_B + 1e-12)
            loss += lam_weight * 0.25 * float(np.sum(s_rc * s_rc))
            d_wB = 0.5 * lam_weight * s_rc * (w_B / np.sqrt(w_B * w_B + 1e-12))
            d_w = 0.5 * lam_weight * s_rc[:, None, :] * (w / np.sqrt(w * w + 1e-12))
            grad_w += d_w + d_wB[:, None, :]
        if w_l2_reg > 0.0:
            loss += w_l2_reg * float(np.sum(w * w))
            grad_w += 2.0 * w_l2_reg * w
        return loss, grad_w.reshape(-1)

    return fn


def check_gradient_fd(fn, x0: np.ndarray, seed: int = 7) -> float:
    rng = np.random.default_rng(seed)
    d = rng.normal(size=x0.shape)
    d /= np.linalg.norm(d)
    eps = 1e-6
    f0, g0 = fn(x0)
    f_plus, _ = fn(x0 + eps * d)
    f_minus, _ = fn(x0 - eps * d)
    fd_deriv = (f_plus - f_minus) / (2.0 * eps)
    an_deriv = float(np.dot(g0, d))
    rel = abs(fd_deriv - an_deriv) / max(1e-12, abs(fd_deriv), abs(an_deriv))
    return rel


def update_u_steepest(u_cur: np.ndarray, w_cur: np.ndarray, T_mat: np.ndarray, *, steps: int = 4, lr: float = 0.02) -> np.ndarray:
    """Refine unit vectors `u_cur (R, B, N)` directly against `||X^T X - T_mat||_F^2`."""
    R, B, N = u_cur.shape
    C = w_cur.shape[2]
    u = u_cur.copy()
    for _ in range(steps):
        U2 = (u[:, :, :, None] * u[:, :, None, :]).reshape(R, B, N * N)
        X_rc = np.einsum("rbc,rbt->rct", w_cur, U2, optimize=True).reshape(R * C, N * N)
        G_X = 4.0 * ((X_rc @ X_rc.T) @ X_rc - X_rc @ T_mat)
        # Contract over c FIRST -> G_P_vec[r, b, p, q] = sum_c w[r,b,c] * G_X[r,c,p,q]
        G_pq = np.einsum("rbc,rcpq->rbpq", w_cur, G_X.reshape(R, C, N, N), optimize=True)
        grad_u = 2.0 * np.einsum("rbpq,rbq->rbp", G_pq, u, optimize=True)
        # Project onto tangent space of unit sphere at each (r, b)
        rad = np.sum(grad_u * u, axis=2, keepdims=True)
        tang = grad_u - rad * u
        g_norm = np.linalg.norm(tang) + 1e-12
        # Armijo line search over normalized retraction
        X0_e2 = float(np.linalg.norm(X_rc.T @ X_rc - T_mat))
        step = lr / max(1.0, float(np.max(np.linalg.norm(tang, axis=2))))
        for _ls in range(5):
            u_try = u - step * tang
            u_try /= np.linalg.norm(u_try, axis=2, keepdims=True)
            U2_try = (u_try[:, :, :, None] * u_try[:, :, None, :]).reshape(R, B, N * N)
            X_try = np.einsum("rbc,rbt->rct", w_cur, U2_try, optimize=True).reshape(R * C, N * N)
            # Fast residual norm comparison without 5776^2 full build? No, just 1 GEMM check here:
            e2_try = float(np.linalg.norm(X_try.T @ X_try - T_mat))
            if e2_try < X0_e2:
                u = u_try
                break
            step *= 0.4
    return u


def score_official(R: int, B: int, C: int, brot: int, J: int, t_pass: int, q_ang: int, metrics: dict) -> dict:
    model = SpinFreeData_V1(R=R, B=B, C=C, N=ORBITALS, chi=dfv.KEEP_BITS, beta=brot)
    oq, iq = model.outer_state_prep_qubit_cost(), model.inner_state_prep_qubit_cost()
    h_pers = int(oq["persistent"]) + int(iq["persistent"])
    h_temp = max(int(oq["temporary"]), int(iq["temporary"]))
    h_toff = int(model.outer_state_prep()) + int(model.inner_state_prep()) + int(model.givens_rotations())
    n_sel = (ORBITALS + R * B - 1).bit_length()
    a_pers = J * brot
    a_temp = q_ang - n_sel - a_pers
    t_tot = 2 * t_pass + h_toff
    q_tot = h_pers + a_pers + max(h_temp, a_temp)
    ok = dfv.passes_accuracy(metrics) and (q_ang <= dfv.QUBIT_CAP)
    sc = float(metrics["lambda_eff"]) * t_tot * q_tot if ok else float("inf")
    return {
        "R": R, "B": B, "C": C, "brot": brot, "J": J, "K": math.ceil(75 / J),
        "A": ORBITALS + R * B, "n_sel": n_sel, "angles_qubits": q_ang,
        "angles_toffoli_per_pass": t_pass, "angles_toffoli": 2 * t_pass,
        "heuristic_toffoli": h_toff, "T_total": t_tot, "Q_total": q_tot,
        "passes_accuracy": dfv.passes_accuracy(metrics),
        "error_1_mHa": 1e3 * float(metrics["error_1"]),
        "error_2_mHa": 1e3 * float(metrics["error_2"]),
        "Lambda": float(metrics["Lambda"]), "E_gap": float(metrics["E_gap"]),
        "lambda_eff": float(metrics["lambda_eff"]),
        "score": sc,
    }


def main() -> int:
    t0 = time.time()
    angle_ver_bin = ROOT / "build" / "dfthcsos_angle_verify_bin.exe"
    tri_hal_bin = ROOT / "build" / "kmb_tri_hal_verify.exe"
    kmx_v46_bin = ROOT / "build" / "kmx_verify_v46_bin.exe"
    for b in (angle_ver_bin, tri_hal_bin, kmx_v46_bin):
        if not b.is_file():
            raise FileNotFoundError(f"Missing {b}")

    src_npz_path = SAMPLE_DFTHC_DIR / "submission.npz"
    raw_npz = np.load(src_npz_path, allow_pickle=False)
    tree_edges = np.asarray(raw_npz["tree_edges"], dtype=np.int64)
    params = load_factorization(src_npz_path)
    params.update(load_fixed_shifts())
    ref = load_reference(check_fcidump())
    w0, W0, S, beta_1 = dfv.native_inputs(params)
    S_f64 = np.asarray(S, dtype=np.float64)
    tei_f64 = np.asarray(ref["tei"], dtype=np.float64)
    T_mat, _ = precompute_tei_target(S_f64, tei_f64)

    u_cont = np.asarray(params["U"], dtype=np.float64)
    u_cont /= np.linalg.norm(u_cont, axis=2, keepdims=True)
    R0, B0, C0 = w0.shape

    v63_baseline = 3355599588.3
    v63_champ_score = 3352503803.4

    best_entry: dict | None = None
    best_payload: dict | None = None
    all_records: list[dict] = []

    def try_evaluate_config(name: str, u_base: np.ndarray, w_base: np.ndarray, W_base: np.ndarray, brot: int, *, do_lbfgs: bool = True, lam_w: float = 0.0) -> None:
        nonlocal best_entry, best_payload
        R, B, C = w_base.shape
        A = ORBITALS + R * B
        n_sel = (A - 1).bit_length()

        w2 = encode_givens_compensated(u_base.reshape(-1, ORBITALS), tree_edges, brot)
        u2_rec = reconstruct_u_vectors(w2 / float(1 << (brot - 1)), tree_edges).reshape(R, B, ORBITALS)
        w_cur = refit_w_to_u(u_base, w_base, u2_rec, ridge=1e-7)

        if do_lbfgs:
            ctx = diff_dx_setup(u2_rec, w_cur, T_mat)
            obj = make_diff_dx_objective(ctx, W_base, lam_weight=lam_w)
            if name == "full_65_60_60" and brot == 11:
                rel_fd = check_gradient_fd(obj, w_cur.reshape(-1))
                print(f"[FD GRAD CHECK] {name} brot={brot}: rel_err={rel_fd:.3e}", flush=True)
                assert rel_fd < 1e-5, f"Gradient check failed: {rel_fd}"
            res = minimize(obj, w_cur.reshape(-1), method="L-BFGS-B", jac=True, options={"maxiter": 60, "ftol": 1e-13, "gtol": 1e-8})
            w_cur = res.x.reshape(R, B, C)

        X_q = reconstruct_x(u2_rec, w_cur)
        h1p = build_h1_prime(ref["h1_thc"], S_f64, beta_1, ref["electrons"], W_base, X_q)
        _, vecs = np.linalg.eigh(h1p)
        w1 = encode_givens_compensated(vecs.T, tree_edges, brot)
        w_all = np.vstack([w1, w2])

        m = evaluate_dfthc_angle_words(
            w_all, w_cur, W_base, S_f64, beta_1, ref,
            brot=brot, tree_edges=tree_edges, energy_upper=UPPER_ENERGY,
        )
        ok = dfv.passes_accuracy(m)
        j_max = (dfv.QUBIT_CAP - (2 * n_sel - 1)) // brot

        if ok:
            # Evaluate valid J in [max(1, j_max-2) .. j_max]
            for J in range(max(1, j_max - 2), j_max + 1):
                deltas = make_deltas(w_all, J)
                t_pass = sum(_count_qrom_toffolis_only(deltas[k]) for k in range(deltas.shape[0]))
                q_ang = (2 * n_sel - 1) + J * brot
                rec = score_official(R, B, C, brot, J, t_pass, q_ang, m)
                rec["name"] = name
                rec["lam_weight"] = lam_w
                all_records.append(rec)
                print(
                    f"  [{name} brot={brot:2d} J={J:2d} lw={lam_w:.0e}] PASS "
                    f"e1={rec['error_1_mHa']:.3f}mHa e2={rec['error_2_mHa']:.3f}mHa "
                    f"lam={rec['lambda_eff']:.5f} T={rec['T_total']} Q={rec['Q_total']} "
                    f"score={rec['score']:.1f} ({v63_baseline/rec['score']:.4f}x)",
                    flush=True,
                )
                if best_entry is None or rec["score"] < best_entry["score"]:
                    best_entry = rec
                    best_payload = {"words": w_all, "u2_rec": u2_rec, "w_cur": w_cur, "W_base": W_base, "J": J, "brot": brot, "R": R, "B": B, "C": C}
        else:
            rec = score_official(R, B, C, brot, j_max, 0, (2 * n_sel - 1) + j_max * brot, m)
            rec["name"] = name
            rec["lam_weight"] = lam_w
            all_records.append(rec)
            print(
                f"  [{name} brot={brot:2d} lw={lam_w:.0e}] FAIL "
                f"e1={rec['error_1_mHa']:.3f}mHa e2={rec['error_2_mHa']:.3f}mHa "
                f"Lambda={rec['Lambda']:.3f} E_gap={rec['E_gap']:.4f}",
                flush=True,
            )

    # Phase 2A: Differential-dX optimization on full (65, 60, 60) across brot = 12, 11, 10
    print("[PHASE 2A] Differential-dX optimization on full (65, 60, 60):", flush=True)
    for brot in (12, 11, 10):
        for lw in ((1e-6, 1e-7) if brot == 12 else (0.0, 1e-7)):
            try_evaluate_config("full_65_60_60", u_cont, w0, W0, brot, do_lbfgs=True, lam_w=lw)

    # Also test 2 rounds of U refinement on brot=11 to attempt breaking e2 <= 20 mHa!
    print("\n[PHASE 2A-U] Alternating U + diff-dX refinement for brot=11, 10:", flush=True)
    w2_11 = encode_givens_compensated(u_cont.reshape(-1, ORBITALS), tree_edges, 11)
    u2_11 = reconstruct_u_vectors(w2_11 / float(1 << 10), tree_edges).reshape(R0, B0, ORBITALS)
    ctx_11 = diff_dx_setup(u2_11, refit_w_to_u(u_cont, w0, u2_11), T_mat)
    w_11 = minimize(make_diff_dx_objective(ctx_11, W0, 0.0), refit_w_to_u(u_cont, w0, u2_11).reshape(-1), method="L-BFGS-B", jac=True, options={"maxiter": 60}).x.reshape(R0, B0, C0)
    u_ref = update_u_steepest(u_cont, w_11, T_mat, steps=3, lr=0.015)
    for brot in (12, 11, 10):
        try_evaluate_config("u_refined_65_60_60", u_ref, w_11, W0, brot, do_lbfgs=True, lam_w=1e-7)

    # Phase 2B: Iterative (R, B, C) rank pruning (A <= 2048 targets!)
    print("\n[PHASE 2B] Iterative (R, B, C) rank pruning:", flush=True)
    r_scores = np.linalg.norm(w0, axis=(1, 2))
    c_scores = np.linalg.norm(w0, axis=(0, 1))
    b_scores = np.linalg.norm(w0, axis=(0, 2))

    prune_specs = [
        ("prune_56_60_60", 56, 60, 60),
        ("prune_48_50_52", 48, 50, 52),
        ("prune_40_48_48", 40, 48, 48),  # A = 76 + 1920 = 1996 <= 2048 (n_sel = 11!)
    ]
    for pname, r_k, b_k, c_k in prune_specs:
        r_idx = np.sort(np.argsort(-r_scores)[:r_k])
        b_idx = np.sort(np.argsort(-b_scores)[:b_k])
        c_idx = np.sort(np.argsort(-c_scores)[:c_k])
        u_sub = u_cont[np.ix_(r_idx, b_idx)].copy()
        w_sub = w0[np.ix_(r_idx, b_idx, c_idx)].copy()
        W_sub = W0[np.ix_(r_idx, c_idx)].copy()

        # Compensate missing R/C variance directly with differential-dX w optimization on continuous u_sub first
        ctx_p = diff_dx_setup(u_sub, w_sub, T_mat)
        w_sub = minimize(make_diff_dx_objective(ctx_p, W_sub, 0.0), w_sub.reshape(-1), method="L-BFGS-B", jac=True, options={"maxiter": 60}).x.reshape(r_k, b_k, c_k)
        u_sub = update_u_steepest(u_sub, w_sub, T_mat, steps=4, lr=0.02)
        for brot in (12, 11):
            try_evaluate_config(pname, u_sub, w_sub, W_sub, brot, do_lbfgs=True, lam_w=1e-7)

    assert best_entry is not None and best_payload is not None, "No passing dfthcsos candidate found!"
    print(
        f"\n[BEST FOUND] {best_entry['name']} (R={best_payload['R']}, B={best_payload['B']}, C={best_payload['C']}, "
        f"brot={best_payload['brot']}, J={best_payload['J']}): score={best_entry['score']:.1f} "
        f"({v63_baseline/best_entry['score']:.4f}x vs baseline)",
        flush=True,
    )

    champ_dir = ROOT / "qcc_apex" / "artifacts" / "dfthcsos_v64_champ"
    if champ_dir.exists():
        shutil.rmtree(champ_dir)
    champ_dir.mkdir(parents=True, exist_ok=True)

    b_words = best_payload["words"]
    b_u2 = best_payload["u2_rec"]
    b_w = best_payload["w_cur"]
    b_W = best_payload["W_base"]
    b_J = best_payload["J"]
    b_brot = best_payload["brot"]
    num_vectors = ORBITALS + best_payload["R"] * best_payload["B"]
    n_sel = (num_vectors - 1).bit_length()

    deltas = make_deltas(b_words, b_J)
    emitted_stats = []
    for k in range(deltas.shape[0]):
        emitted_stats.append(emit_qrom_angle_k_kmx(deltas[k], b_brot, champ_dir / f"angle_k_{k}.kmx", k))

    h2_i_new = b_W + np.sum(b_w, axis=1)
    np.savez(
        champ_dir / "submission.npz",
        U=np.ascontiguousarray(b_u2, dtype="<f8"),
        W=np.ascontiguousarray(b_w, dtype="<f8"),
        H2_I=np.ascontiguousarray(h2_i_new, dtype="<f8"),
        H1_I=np.array(float(raw_npz["H1_I"].item()), dtype="<f8"),
        Hsym_lower=np.ascontiguousarray(raw_npz["Hsym_lower"], dtype="<f8"),
        tree_edges=np.ascontiguousarray(tree_edges, dtype="<i4"),
    )

    # Full C verification: dfthcsos_angle_verify_bin + word recovery + Tri-HAL + KMX-v46
    ver_json = ROOT / "qcc_apex" / "artifacts" / "dfthcsos_v64_c_verify.json"
    words_bin = ROOT / "qcc_apex" / "artifacts" / "dfthcsos_v64_recovered_words.bin"
    p_ang = subprocess.run(
        [
            str(angle_ver_bin), str(champ_dir),
            "--num-vectors", str(num_vectors), "--num-angles", str(ORBITALS - 1),
            "--threads", "8", "--dump-words", str(words_bin), "--json", str(ver_json),
        ],
        cwd=str(ROOT), capture_output=True, text=True,
    )
    print(f"[C ANGLE VERIFY] exit={p_ang.returncode} {p_ang.stdout.strip()}", flush=True)
    if p_ang.returncode != 0:
        raise RuntimeError(f"dfthcsos_angle_verify_bin FAILED: {p_ang.stderr} {p_ang.stdout}")

    recovered = np.fromfile(words_bin, dtype=np.int64).reshape(num_vectors, ORBITALS - 1)
    if not np.array_equal(recovered, b_words):
        raise RuntimeError("Recovered C words differ from expected words!")

    m_rec = evaluate_dfthc_angle_words(
        recovered, b_w, b_W, S_f64, beta_1, ref,
        brot=b_brot, tree_edges=tree_edges, energy_upper=UPPER_ENERGY,
    )
    if not dfv.passes_accuracy(m_rec):
        raise RuntimeError(f"Recovered words failed accuracy gate: {m_rec}")
    c_ver = json.loads(ver_json.read_text(encoding="utf-8"))

    kmx_files = sorted(champ_dir.glob("angle_k_*.kmx"), key=lambda p: int(p.stem.split("_")[-1]))
    hal_ok = v46_ok = 0
    for kf in kmx_files:
        p_h = subprocess.run([str(tri_hal_bin), str(kf), str(n_sel), str(b_J * b_brot), str(dfv.QUBIT_CAP)], cwd=str(ROOT), capture_output=True, text=True)
        if p_h.returncode != 0 or "anc_clean=1 dirty=0" not in p_h.stdout:
            raise RuntimeError(f"Tri-HAL failed on {kf}: {p_h.stdout}")
        hal_ok += 1
        p_v = subprocess.run([str(kmx_v46_bin), str(kf)], cwd=str(ROOT), capture_output=True, text=True)
        if p_v.returncode != 0 or "hmr_phase_errs=0" not in p_v.stdout:
            raise RuntimeError(f"KMX-v46 failed on {kf}: {p_v.stdout}")
        v46_ok += 1

    final_score = score_official(best_payload["R"], best_payload["B"], best_payload["C"], b_brot, b_J, int(c_ver["toffolis_per_pass"]), int(c_ver["Q_max"]), m_rec)
    final_score["improvement_vs_baseline"] = v63_baseline / final_score["score"]
    final_score["improvement_vs_v63"] = v63_champ_score / final_score["score"]
    print(
        f"[CHAMP CERTIFIED] Tri-HAL={hal_ok}/{len(kmx_files)} KMX-v46={v46_ok}/{len(kmx_files)} "
        f"score={final_score['score']:.1f} ({final_score['improvement_vs_baseline']:.4f}x vs baseline)",
        flush=True,
    )

    rep_path = ROOT / "iterations" / "v64_dfthcsos_report.json"
    rep_path.write_text(
        json.dumps(
            {
                "baseline_score": v63_baseline,
                "v63_score": v63_champ_score,
                "champion_dir": str(champ_dir),
                "champion_final": final_score,
                "c_angle_verify": c_ver,
                "tri_hal_certified": f"{hal_ok}/{len(kmx_files)}",
                "kmx_v46_certified": f"{v46_ok}/{len(kmx_files)}",
                "trials": all_records,
                "elapsed_sec": round(time.time() - t0, 3),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
