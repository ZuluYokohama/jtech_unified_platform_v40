#!/usr/bin/env python3
"""
compile_dfthcsos_q128_champ.py
------------------------------
Official Benchmark III (`dfthcsos`, FeMoCo76o113e) optimizer, circuit compiler & C11/OpenMP verifier:
  - Imports official `dfthcsos.verify` and `dfthcsos.scoreinfra` (`reference`, `dfthc_math`, `costs_prepare`)
  - Bottom-up error-compensated Givens tree encoding `encode_givens_compensated()`
  - Closed-form Gram initialization `refit_w_to_u()` + BLAS L-BFGS-B refit of `(w, H2_I)` against
    the shifted target two-electron tensor `T_target = tei + 0.5*(S (x) I + I (x) S)` while
    minimizing `error_2^2 + alpha * lambda_h2` and preserving `E_gap > 3.914898` & `Lambda > 49.0`
  - Recomputes exact `h1_prime(U_q, w_refit, W_rho_c)` eigenvectors and encodes rows `0..75`
  - Sweeps `brot in (12, 11, 10, 9)` and valid `J <= floor((128 - 23) / brot)` under `Q <= 128`
  - Emits pure `.kmx` `angle_k_0..angle_k_{K-1}.kmx` + clean `submission.npz`, and certifies every
    circuit with `dfthcsos_angle_verify_bin.exe`, `kmb_tri_hal_verify.exe <kmx> <n_sel> <J*brot> 128`,
    and `kmx_verify_v46_bin.exe`, plus cross-checks recovered binary words via `evaluate_dfthc_angle_words()`.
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


def encode_givens_compensated(u_mat: np.ndarray, tree_edges: np.ndarray, brot: int) -> np.ndarray:
    """Bottom-up error-compensated Givens tree encoder (exact inverse of `reconstruct_u_vectors`)."""
    v = np.asarray(u_mat, dtype=np.float64).copy()
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    words = np.zeros((v.shape[0], len(tree_edges)), dtype=np.int64)
    scale = float(1 << (brot - 1))
    mod = 1 << brot
    for t in range(len(tree_edges) - 1, -1, -1):
        pi, ci = int(tree_edges[t, 0]), int(tree_edges[t, 1])
        vp, vc = v[:, pi].copy(), v[:, ci].copy()
        w_int = np.rint((np.arctan2(vc, vp) / np.pi) * scale).astype(np.int64) % mod
        words[:, t] = w_int
        th_q = np.pi * (w_int / scale)
        cs, sn = np.cos(th_q), np.sin(th_q)
        v[:, pi] = cs * vp + sn * vc
        v[:, ci] = -sn * vp + cs * vc
    return words


def refit_w_to_u(u_orig: np.ndarray, w_orig: np.ndarray, u_q: np.ndarray, ridge: float = 1e-7) -> np.ndarray:
    """Closed-form Gram projection of `w_orig` onto quantized `u_q` basis per `rho`."""
    w_new = np.empty_like(w_orig, dtype=np.float64)
    eye = ridge * np.eye(u_orig.shape[1])
    for r in range(u_orig.shape[0]):
        Uq, Uo = u_q[r], u_orig[r]
        G = (Uq @ Uq.T) ** 2 + eye
        M = (Uq @ Uo.T) ** 2
        w_new[r] = np.linalg.solve(G, M @ w_orig[r])
    return w_new


def precompute_tei_target(S_f64: np.ndarray, tei_f64: np.ndarray) -> tuple[np.ndarray, float]:
    N = S_f64.shape[0]
    I_N = np.eye(N, dtype=np.float64)
    T_mat = (
        tei_f64 + 0.5 * (S_f64[:, :, None, None] * I_N[None, None, :, :] + I_N[:, :, None, None] * S_f64[None, None, :, :])
    ).reshape(N * N, N * N)
    return T_mat, float(np.sum(T_mat * T_mat))


def precompute_u2_kernel(u_q: np.ndarray, T_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact Gram K (R*B, R*B) and diagonal target overlaps B_diag (R, B, B) ONCE per brot."""
    R, B, N = u_q.shape
    U_flat = u_q.reshape(R * B, N)
    K = (U_flat @ U_flat.T) ** 2
    U2 = (u_q[:, :, :, None] * u_q[:, :, None, :]).reshape(R, B, N * N)
    V = (U2.reshape(R * B, N * N) @ T_mat).reshape(R, B, N * N)
    B_diag = np.matmul(U2, V.swapaxes(1, 2))
    return K, B_diag


def refit_w_lbfgs_tei(
    w_init: np.ndarray,
    W_rho_c: np.ndarray,
    K: np.ndarray,
    B_diag: np.ndarray,
    norm_T2: float,
    *,
    lam_weight: float = 0.0,
    maxiter: int = 60,
) -> np.ndarray:
    """Fast O((R*B)^2 * B) exact L-BFGS-B refinement of `w` in the quantized `u_q` basis."""
    R, B, C = w_init.shape
    K_blk = K.reshape(R, B, R, B)
    # K_view[r', r*b, b'] = K[(r,b), (r',b')] for batched K @ P_blk
    K_view = K_blk.transpose(2, 0, 1, 3).reshape(R, R * B, B)
    K_rows = K.reshape(R, B, R * B)

    def loss_and_grad(w_flat: np.ndarray) -> tuple[float, np.ndarray]:
        w = w_flat.reshape(R, B, C)
        P = np.matmul(w, w.swapaxes(1, 2))  # (R, B, B)
        # KP_view[r', r*b, b''] = (K @ P)[(r, b), (r', b'')]
        KP_view = np.matmul(K_view, P)  # (R, R*B, B)
        KP = KP_view.reshape(R, R, B, B).transpose(1, 2, 0, 3).reshape(R * B, R * B)

        err2_sq = float(np.sum(KP * KP.T) - 2.0 * np.sum(P * B_diag) + norm_T2)

        # Diagonal blocks of (K @ KP): G_kpk[r] = K_rows[r] @ KP[:, r*B:(r+1)*B]
        KP_cols = KP_view.swapaxes(1, 2)  # Wait: KP_view[r', r*B, b''] IS KP[:, r'*B:(r'+1)*B]!
        G_P = 2.0 * (np.matmul(K_rows, KP_view) - B_diag)  # (R, B, B)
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

        return loss, grad_w.reshape(-1)

    res = minimize(loss_and_grad, w_init.reshape(-1), method="L-BFGS-B", jac=True, options={"maxiter": maxiter, "ftol": 1e-12})
    return res.x.reshape(R, B, C)


def make_deltas(angle_words: np.ndarray, batch_size: int) -> np.ndarray:
    num_vectors, num_angles = angle_words.shape
    K = max(1, math.ceil(num_angles / batch_size))
    padded = np.zeros((num_vectors, K * batch_size), dtype=np.int64)
    padded[:, :num_angles] = angle_words
    batches = padded.reshape(num_vectors, K, batch_size).transpose(1, 0, 2)
    deltas = batches.copy()
    deltas[1:] ^= batches[:-1]
    return deltas


def _count_qrom_toffolis_only(delta: np.ndarray) -> int:
    num_rows = delta.shape[0]
    num_bits = (num_rows - 1).bit_length()
    toff = 0

    def node(level: int, lo: int, hi: int) -> None:
        nonlocal toff
        if lo >= num_rows:
            return
        sub = delta[lo : min(hi, num_rows)]
        if np.all(sub == 0):
            return
        if hi <= num_rows and (hi - lo == 1 or np.all(sub == sub[0:1])):
            return
        mid = (lo + hi) // 2
        if num_rows <= mid:
            node(level + 1, lo, mid)
            return
        toff += 1
        node(level + 1, lo, mid)
        node(level + 1, mid, hi)

    half = 1 << (num_bits - 1)
    node(1, 0, half)
    node(1, half, 2 * half)
    return toff


def emit_qrom_angle_k_kmx(delta: np.ndarray, brot: int, out_path: Path, k_idx: int) -> dict:
    num_rows, batch_size = delta.shape
    n_sel = (num_rows - 1).bit_length()
    n_anc = max(0, n_sel - 1)
    num_qubits = n_sel + batch_size * brot + n_anc

    sel_q = list(range(0, n_sel))
    word_regs = [list(range(n_sel + j * brot, n_sel + (j + 1) * brot)) for j in range(batch_size)]
    anc_q = list(range(n_sel + batch_size * brot, num_qubits))
    bits = [sel_q[i] for i in reversed(range(n_sel))]

    lines: list[str] = [f"# ANGLE_{k_idx} (Q={num_qubits}, n_sel={n_sel}, J={batch_size}, brot={brot})"]
    lines.append('REGISTER r0 "selection"')
    for q in sel_q:
        lines.append(f"APPEND_TO_REGISTER q{q} r0")
    for j, wreg in enumerate(word_regs):
        lines.append(f'REGISTER r{j + 1} "word_{j}"')
        for q in wreg:
            lines.append(f"APPEND_TO_REGISTER q{q} r{j + 1}")

    c_idx = 0
    toff = 0

    def load(row: int, control: int) -> None:
        row_vals = delta[row]
        for j in range(batch_size):
            val = int(row_vals[j])
            if val == 0:
                continue
            for b in reversed(range(brot)):
                if (val >> b) & 1:
                    lines.append(f"CX q{control} q{word_regs[j][b]}")

    def node(control: int, level: int, lo: int, hi: int) -> None:
        nonlocal c_idx, toff
        if lo >= num_rows:
            return
        sub = delta[lo : min(hi, num_rows)]
        if np.all(sub == 0):
            return
        if hi <= num_rows and (hi - lo == 1 or np.all(sub == sub[0:1])):
            load(lo, control)
            return
        mid = (lo + hi) // 2
        if num_rows <= mid:
            node(control, level + 1, lo, mid)
            return
        bit_q = bits[level]
        anc = anc_q[level - 1]
        lines.append(f"X q{bit_q}")
        lines.append(f"CCX q{control} q{bit_q} q{anc}")
        toff += 1
        lines.append(f"X q{bit_q}")
        node(anc, level + 1, lo, mid)
        lines.append(f"CX q{control} q{anc}")
        node(anc, level + 1, mid, hi)
        lines.append(f"HMR q{anc} b{c_idx}")
        lines.append(f"CZ q{control} q{bit_q} if b{c_idx}")
        c_idx += 1

    half = 1 << (n_sel - 1)
    lines.append(f"X q{bits[0]}")
    node(bits[0], 1, 0, half)
    lines.append(f"X q{bits[0]}")
    node(bits[0], 1, half, 2 * half)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"k": k_idx, "num_qubits": num_qubits, "toffolis": toff, "hmr": c_idx, "ops": len(lines)}


def score_candidate(
    R: int, B: int, C: int,
    brot: int, J: int,
    angles_toff_per_pass: int, angles_qubits: int,
    metrics: dict,
) -> dict:
    model = SpinFreeData_V1(R=R, B=B, C=C, N=ORBITALS, chi=dfv.KEEP_BITS, beta=brot)
    oq = model.outer_state_prep_qubit_cost()
    iq = model.inner_state_prep_qubit_cost()
    h_pers = int(oq["persistent"]) + int(iq["persistent"])
    h_temp = max(int(oq["temporary"]), int(iq["temporary"]))
    h_toff = int(model.outer_state_prep()) + int(model.inner_state_prep()) + int(model.givens_rotations())

    n_sel = (ORBITALS + R * B - 1).bit_length()
    a_pers = J * brot
    a_temp = angles_qubits - n_sel - a_pers

    t_angles = 2 * angles_toff_per_pass
    t_total = t_angles + h_toff
    q_total = h_pers + a_pers + max(h_temp, a_temp)

    ok = dfv.passes_accuracy(metrics) and (angles_qubits <= dfv.QUBIT_CAP)
    score = float(metrics["lambda_eff"]) * t_total * q_total if ok else float("inf")
    return {
        "brot": brot,
        "J": J,
        "K": math.ceil((ORBITALS - 1) / J),
        "angles_qubits": angles_qubits,
        "angles_within_cap": angles_qubits <= dfv.QUBIT_CAP,
        "angles_toffoli_per_pass": angles_toff_per_pass,
        "angles_toffoli": t_angles,
        "heuristic_toffoli": h_toff,
        "T_total": t_total,
        "heuristic_persistent_qubits": h_pers,
        "heuristic_temporary_qubits": h_temp,
        "angles_persistent_qubits": a_pers,
        "angles_temporary_qubits": a_temp,
        "Q_total": q_total,
        "passes_accuracy": dfv.passes_accuracy(metrics),
        "score": score,
    }


def main() -> int:
    t0 = time.time()
    angle_ver_bin = ROOT / "build" / "dfthcsos_angle_verify_bin.exe"
    tri_hal_bin = ROOT / "build" / "kmb_tri_hal_verify.exe"
    kmx_v46_bin = ROOT / "build" / "kmx_verify_v46_bin.exe"
    for b in (angle_ver_bin, tri_hal_bin, kmx_v46_bin):
        if not b.is_file():
            raise FileNotFoundError(f"Missing verifier binary {b}")

    src_npz_path = SAMPLE_DFTHC_DIR / "submission.npz"
    raw_npz = np.load(src_npz_path, allow_pickle=False)
    words12 = np.asarray(raw_npz["angle_words"], dtype=np.int64)
    tree_edges = np.asarray(raw_npz["tree_edges"], dtype=np.int64)
    R, B, C = raw_npz["W"].shape
    num_vectors = ORBITALS + R * B
    n_sel = (num_vectors - 1).bit_length()

    print("[INIT] Loading FeMoCo76o113e reference FCIDUMP & integrals...", flush=True)
    params = load_factorization(src_npz_path)
    params.update(load_fixed_shifts())
    ref = load_reference(check_fcidump())
    w0, W0, S, beta_1 = dfv.native_inputs(params)

    u_cont = np.asarray(params["U"], dtype=np.float64)
    u_cont = u_cont / np.linalg.norm(u_cont, axis=2, keepdims=True)
    tei_f64 = np.asarray(ref["tei"], dtype=np.float64)
    S_f64 = np.asarray(S, dtype=np.float64)
    T_mat, norm_T2 = precompute_tei_target(S_f64, tei_f64)

    # 1. Exact baseline reproduction
    m12_base = evaluate_dfthc_angle_words(
        words12, w0, W0, S, beta_1, ref,
        brot=12, tree_edges=tree_edges, energy_upper=UPPER_ENERGY,
    )
    base_res = score_candidate(R, B, C, brot=12, J=8, angles_toff_per_pass=39740, angles_qubits=119, metrics=m12_base)
    print(
        f"[OFFICIAL BASELINE] e1={1e3*m12_base['error_1']:.4f}mHa e2={1e3*m12_base['error_2']:.4f}mHa "
        f"lam_eff={m12_base['lambda_eff']:.6f} score={base_res['score']:.1f}",
        flush=True,
    )

    # 2. Compensated Givens + fast reduced K/B L-BFGS-B refit across brot = 12, 11, 10, 9
    sweep_rows = []
    configs_data: dict[int, dict] = {}
    for brot in (12, 11, 10, 9):
        w2 = encode_givens_compensated(u_cont.reshape(-1, ORBITALS), tree_edges, brot)
        u2_rec = reconstruct_u_vectors(w2 / float(1 << (brot - 1)), tree_edges).reshape(u_cont.shape)
        w_gram = refit_w_to_u(u_cont, w0, u2_rec, ridge=1e-7)
        K_mat, B_diag = precompute_u2_kernel(u2_rec, T_mat)

        best_m_b = None
        best_w_b = w_gram
        best_words_b = None
        best_lw = -1.0
        trials = [(None, 0), (1e-8, 60), (0.0, 60)] if brot == 12 else [(0.0, 80), (1e-9, 80)]
        for lw, mit in trials:
            if lw is None:
                w_opt = w_gram
            else:
                w_opt = refit_w_lbfgs_tei(w_gram, W0, K_mat, B_diag, norm_T2, lam_weight=lw, maxiter=mit)
            X_opt = reconstruct_x(u2_rec, w_opt)
            h1p_opt = build_h1_prime(ref["h1_thc"], S_f64, beta_1, ref["electrons"], W0, X_opt)
            _, vecs_opt = np.linalg.eigh(h1p_opt)
            w1 = encode_givens_compensated(vecs_opt.T, tree_edges, brot)
            w_all = np.vstack([w1, w2])
            m_b = evaluate_dfthc_angle_words(
                w_all, w_opt, W0, S_f64, beta_1, ref,
                brot=brot, tree_edges=tree_edges, energy_upper=UPPER_ENERGY,
            )
            tag = "gram" if lw is None else f"{lw:.0e}"
            print(
                f"  [REFIT brot={brot:2d} lw={tag}] pass={str(dfv.passes_accuracy(m_b)):5s} "
                f"e1={1e3*m_b['error_1']:6.3f}mHa e2={1e3*m_b['error_2']:6.3f}mHa "
                f"Lambda={m_b['Lambda']:.4f} E_gap={m_b['E_gap']:.4f} lam_eff={m_b['lambda_eff']:.6f}",
                flush=True,
            )
            if best_m_b is None or (
                (dfv.passes_accuracy(m_b) and not dfv.passes_accuracy(best_m_b))
                or (dfv.passes_accuracy(m_b) == dfv.passes_accuracy(best_m_b) and (m_b["error_2"] < best_m_b["error_2"] if not dfv.passes_accuracy(m_b) else m_b["lambda_eff"] < best_m_b["lambda_eff"]))
            ):
                best_m_b = m_b
                best_w_b = w_opt
                best_words_b = w_all
                best_lw = -1.0 if lw is None else lw

        clean_m = {k: (bool(v) if isinstance(v, (bool, np.bool_)) else float(v)) for k, v in best_m_b.items()}
        clean_m["passes_accuracy"] = dfv.passes_accuracy(best_m_b)
        clean_m["brot"] = brot
        clean_m["lam_weight"] = best_lw
        sweep_rows.append(clean_m)
        if dfv.passes_accuracy(best_m_b):
            configs_data[brot] = {"words": best_words_b, "u2_rec": u2_rec, "w_refit": best_w_b, "metrics": clean_m}
        elif best_m_b["error_1"] > dfv.ERROR_1_THRESHOLD:
            print(f"  [EARLY STOP SWEEP] error_1={1e3*best_m_b['error_1']:.3f}mHa > 20mHa at brot={brot}", flush=True)
            break

    # 3. Sweep J <= (128 - 23) // brot for all passing brot values
    all_candidates = []
    max_w_bits = dfv.QUBIT_CAP - (2 * n_sel - 1)
    for brot, data in configs_data.items():
        words = data["words"]
        m = data["metrics"]
        for J in range(1, max_w_bits // brot + 1):
            deltas = make_deltas(words, J)
            t_pass = sum(_count_qrom_toffolis_only(deltas[k]) for k in range(deltas.shape[0]))
            q_ang = (2 * n_sel - 1) + J * brot
            rec = score_candidate(R, B, C, brot=brot, J=J, angles_toff_per_pass=t_pass, angles_qubits=q_ang, metrics=m)
            rec["metrics"] = m
            all_candidates.append(rec)

    all_candidates.sort(key=lambda r: r["score"])
    print("\n[TOP PASSING Q<=128 CANDIDATES]", flush=True)
    for r in all_candidates[:6]:
        print(
            f"  brot={r['brot']:2d} J={r['J']:2d} K={r['K']:2d} Q_ang={r['angles_qubits']:3d} "
            f"T_ang={r['angles_toffoli']:6d} T_tot={r['T_total']:6d} Q_tot={r['Q_total']:3d} "
            f"lam_eff={r['metrics']['lambda_eff']:.6f} score={r['score']:.1f} ({base_res['score']/r['score']:.4f}x)",
            flush=True,
        )

    best = all_candidates[0]
    best_brot, best_J = int(best["brot"]), int(best["J"])
    bdata = configs_data[best_brot]
    best_words = bdata["words"]
    w_refit = bdata["w_refit"]
    u2_rec = bdata["u2_rec"]

    # Export champion family + clean spec-compliant submission.npz (float64 for refitted W/H2_I precision)
    champ_dir = ROOT / "qcc_apex" / "artifacts" / "dfthcsos_q128_champ"
    if champ_dir.exists():
        shutil.rmtree(champ_dir)
    champ_dir.mkdir(parents=True, exist_ok=True)

    deltas = make_deltas(best_words, best_J)
    emitted_stats = []
    for k in range(deltas.shape[0]):
        emitted_stats.append(emit_qrom_angle_k_kmx(deltas[k], best_brot, champ_dir / f"angle_k_{k}.kmx", k))

    h2_i_new = W0 + np.sum(w_refit, axis=1)
    np.savez(
        champ_dir / "submission.npz",
        U=np.ascontiguousarray(u2_rec, dtype="<f8"),
        W=np.ascontiguousarray(w_refit, dtype="<f8"),
        H2_I=np.ascontiguousarray(h2_i_new, dtype="<f8"),
        H1_I=np.array(float(raw_npz["H1_I"].item()), dtype="<f8"),
        Hsym_lower=np.ascontiguousarray(raw_npz["Hsym_lower"], dtype="<f8"),
        tree_edges=np.ascontiguousarray(tree_edges, dtype="<i4"),
    )

    # 4. Run C11/OpenMP dfthcsos_angle_verify_bin + Tri-HAL (n_sel, J*brot, 128) + KMX-v46
    ver_json = ROOT / "qcc_apex" / "artifacts" / "dfthcsos_q128_c_verify.json"
    words_bin = ROOT / "qcc_apex" / "artifacts" / "dfthcsos_q128_recovered_words.bin"
    p_ang = subprocess.run(
        [
            str(angle_ver_bin),
            str(champ_dir),
            "--num-vectors", str(num_vectors),
            "--num-angles", str(ORBITALS - 1),
            "--threads", "8",
            "--dump-words", str(words_bin),
            "--json", str(ver_json),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    print(f"\n[C ANGLE VERIFY] exit={p_ang.returncode} {p_ang.stdout.strip()}", flush=True)
    if p_ang.returncode != 0:
        raise RuntimeError(f"dfthcsos_angle_verify_bin FAILED: {p_ang.stderr} {p_ang.stdout}")

    recovered = np.fromfile(words_bin, dtype=np.int64).reshape(num_vectors, ORBITALS - 1)
    if not np.array_equal(recovered, best_words):
        raise RuntimeError("Recovered words mismatch expected best_words!")

    m_rec = evaluate_dfthc_angle_words(
        recovered, w_refit, W0, S_f64, beta_1, ref,
        brot=best_brot, tree_edges=tree_edges, energy_upper=UPPER_ENERGY,
    )
    if not dfv.passes_accuracy(m_rec):
        raise RuntimeError(f"Recovered words failed accuracy gate: {m_rec}")
    c_ver_data = json.loads(ver_json.read_text(encoding="utf-8"))

    kmx_files = sorted(champ_dir.glob("angle_k_*.kmx"), key=lambda p: int(p.stem.split("_")[-1]))
    n_out_bits = best_J * best_brot
    hal_ok = 0
    v46_ok = 0
    for kf in kmx_files:
        p_hal = subprocess.run(
            [str(tri_hal_bin), str(kf), str(n_sel), str(n_out_bits), str(dfv.QUBIT_CAP)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        if p_hal.returncode != 0 or "anc_clean=1 dirty=0" not in p_hal.stdout:
            raise RuntimeError(f"Tri-HAL failed on {kf}: {p_hal.stdout}")
        hal_ok += 1
        p_v46 = subprocess.run([str(kmx_v46_bin), str(kf)], cwd=str(ROOT), capture_output=True, text=True)
        if p_v46.returncode != 0 or "hmr_phase_errs=0" not in p_v46.stdout:
            raise RuntimeError(f"KMX-v46 failed on {kf}: {p_v46.stdout}")
        v46_ok += 1

    print(f"[CERTIFIED] words_exact=True Tri-HAL={hal_ok}/{len(kmx_files)} KMX-v46={v46_ok}/{len(kmx_files)}", flush=True)

    final_res = score_candidate(
        R, B, C,
        brot=best_brot,
        J=best_J,
        angles_toff_per_pass=int(c_ver_data["toffolis_per_pass"]),
        angles_qubits=int(c_ver_data["Q_max"]),
        metrics=m_rec,
    )
    final_res["baseline_score"] = base_res["score"]
    final_res["improvement_vs_baseline"] = base_res["score"] / final_res["score"]

    report = {
        "system": "FeMoCo76o113e",
        "baseline": base_res,
        "brot_refit_sweep": sweep_rows,
        "top_candidates": all_candidates[:8],
        "champion_dir": str(champ_dir),
        "champion_final": final_res,
        "champion_recovered_metrics": {k: (bool(v) if isinstance(v, (bool, np.bool_)) else float(v)) for k, v in m_rec.items()},
        "c_angle_verify": c_ver_data,
        "tri_hal_certified": f"{hal_ok}/{len(kmx_files)}",
        "kmx_v46_certified": f"{v46_ok}/{len(kmx_files)}",
        "emitted_circuits": emitted_stats,
        "elapsed_sec": round(time.time() - t0, 3),
    }
    rep_path = ROOT / "iterations" / "v63_dfthcsos_q128_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"\n[SAVED] {rep_path} ({report['elapsed_sec']}s) — score={final_res['score']:.1f} "
        f"({final_res['improvement_vs_baseline']:.4f}x vs baseline)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
