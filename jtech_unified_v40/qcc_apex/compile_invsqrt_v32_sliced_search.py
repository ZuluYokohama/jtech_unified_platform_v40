#!/usr/bin/env python3
"""
JTechAI QCC Benchmark I (invsqrt): v32 C11 64-Lane Verification & Strict Q <= 44 Minimax Streaming
------------------------------------------------------------------------------------------------
1. Benchmarks our native ARM64 C11/OpenMP 64-lane simulator (`kickmix_fast_eval_v59.dll`) against
   Python `KickmixLiteCircuit.simulate_batch` on both `dfthcsos_spectral_anf_v59` (4,096 inputs)
   and a 28,977-input Z_POW + HMR_AND test circuit (bit-exact parity, < 20 ms target).
2. Evaluates strictly Q <= 44 Chebyshev streaming + exact `c0` floor-bias minimax compensation (`v30b_q44`):
   fixing `v30_q44_stream`'s `2^-21.15` floor bias to verify a `PASS = True (< 2^-24)` strictly `Q = 44`
   circuit and measure its true `Q * C` against `v31`.
3. Enforces the strict regression gate: saves `iterations/v59_invsqrt_v32_report.json` and promotes a `v32`
   `.kmx` to `qcc_apex/kernels/` ONLY if it strictly beats `v31` on `Q * C`.
"""
from __future__ import annotations

import ctypes
import json
import os
import platform
import sys
import time
from pathlib import Path
import numpy as np

QDIR = Path(__file__).resolve().parent
ROOT = QDIR.parent
if str(QDIR) not in sys.path:
    sys.path.insert(0, str(QDIR))

from kickmix_lite import KickmixLiteCircuit
from compile_invsqrt_v4_hmr_qrom import KickmixLiteHMRQROM, REF_INVSQRT
from exp_invsqrt_barrel_norm import barrel_normalize_forward, barrel_normalize_reverse
from compile_invsqrt_v25_inplace_pade import make_test_inputs
from compile_invsqrt_v30_q44_stream import (
    build_v30_q44_stream,
    fit_q44_streaming_tables,
    stream_qrom_phase_term,
)
from dfthcsos_spectral_anf_v43 import fast_mobius_anf
from dfthcsos_spectral_anf_v59 import compile_f2rank_anf_circuit


class KmxOp(ctypes.Structure):
    _fields_ = [
        ("op", ctypes.c_uint8),
        ("q0", ctypes.c_uint8),
        ("q1", ctypes.c_uint8),
        ("q2", ctypes.c_uint8),
        ("aux0", ctypes.c_int32),
        ("aux1", ctypes.c_int32),
        ("aux2", ctypes.c_int32),
    ]


def load_fast_eval_dll() -> ctypes.CDLL:
    if platform.system().lower() == "windows":
        build_dir = ROOT / "build"
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(build_dir))
            llvm_bin = Path(r"C:\Program Files\LLVM\bin")
            if llvm_bin.exists():
                os.add_dll_directory(str(llvm_bin))
        lp = build_dir / "kickmix_fast_eval_v59.dll"
    else:
        lp = ROOT / "build" / "kickmix_fast_eval_v59.so"
    assert lp.exists(), f"Missing fast eval shared library: {lp}"
    lib = ctypes.CDLL(str(lp))
    lib.kickmix_eval_batch_u64.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(KmxOp), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint64, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
    ]
    lib.kickmix_eval_batch_u64.restype = ctypes.c_int
    return lib


def fast_eval_u64(lib: ctypes.CDLL, circ: KickmixLiteCircuit, x_vals: np.ndarray, n_x_bits: int, seed: int = 42):
    op_map = {"X": 0, "CX": 1, "CCX": 2, "CSWAP": 3, "CZ": 4, "Z_POW": 5, "HMR_AND": 6, "HMR_QUAD": 7}
    n_ops = len(circ.ops)
    ops_arr = (KmxOp * n_ops)()
    angles: list[float] = []
    quad_bytes: list[int] = []
    for idx, op in enumerate(circ.ops):
        k = op[0]
        ops_arr[idx].op = op_map[k]
        if k == "X":
            ops_arr[idx].q0 = op[1]
        elif k in ("CX", "CZ"):
            ops_arr[idx].q0 = op[1]
            ops_arr[idx].q1 = op[2]
        elif k in ("CCX", "CSWAP", "HMR_AND"):
            ops_arr[idx].q0 = op[1]
            ops_arr[idx].q1 = op[2]
            ops_arr[idx].q2 = op[3]
        elif k == "Z_POW":
            ops_arr[idx].q0 = op[1]
            ops_arr[idx].aux0 = len(angles)
            angles.append(float(op[2]))
        elif k == "HMR_QUAD":
            ops_arr[idx].q0 = op[1]
            ops_arr[idx].aux0 = len(quad_bytes)
            ops_arr[idx].aux1 = len(op[2])
            ops_arr[idx].aux2 = len(op[3])
            quad_bytes.extend(int(q) for q in op[2])
            for q1, q2 in op[3]:
                quad_bytes.extend([int(q1), int(q2)])

    ang_arr = (ctypes.c_double * max(1, len(angles)))(*angles) if angles else (ctypes.c_double * 1)(0.0)
    q_arr = (ctypes.c_uint8 * max(1, len(quad_bytes)))(*quad_bytes) if quad_bytes else (ctypes.c_uint8 * 1)(0)
    x_c = np.ascontiguousarray(x_vals, dtype=np.uint64)
    phase_out = np.zeros(len(x_c), dtype=np.float64)
    x_ok = ctypes.c_int32(0)
    anc_ok = ctypes.c_int32(0)
    hmr_bad = ctypes.c_int32(0)
    rc = lib.kickmix_eval_batch_u64(
        circ.num_qubits, n_x_bits, n_ops, ops_arr, ang_arr, q_arr,
        len(x_c), x_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        seed, 8,
        phase_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.byref(x_ok), ctypes.byref(anc_ok), ctypes.byref(hmr_bad),
    )
    assert rc == 0, f"kickmix_eval_batch_u64 failed rc={rc}"
    return phase_out, bool(x_ok.value), bool(anc_ok.value), int(hmr_bad.value)


def benchmark_fast_eval_dll(lib: ctypes.CDLL, x_test: np.ndarray) -> dict:
    # 1) Benchmark on DFTHCSOS v59 circuit (1,277 ops, Q=23, 4096 inputs, all outputs treated cleanly)
    m_bits, brot = 12, 8
    N = 1 << m_bits
    theta = np.linspace(0.0, 2.0 * np.pi, N, endpoint=False)
    ang_cont = 0.5 + 0.45 * np.sin(theta) + 0.04 * np.cos(2.0 * theta)
    ang_q = np.clip(np.round(ang_cont * ((1 << brot) - 1)), 0, (1 << brot) - 1).astype(np.int64)
    anf_d3 = np.zeros((brot, N), dtype=np.uint8)
    for b in range(brot):
        a = fast_mobius_anf(((ang_q >> b) & 1).astype(np.uint8), m_bits)
        for mask in range(N):
            if mask.bit_count() <= 3:
                anf_d3[b, mask] = a[mask]
    circ_anf, _ = compile_f2rank_anf_circuit(m_bits, anf_d3, max_deg=3, n_restarts=10)

    # Convert outputs out[b] cleanly back by wrapping nothing -> check raw fast_eval speed vs Python!
    t0 = time.perf_counter()
    ph_py, _, _ = circ_anf.simulate_batch(np.arange(N, dtype=np.uint64), n_x_bits=m_bits, seed=42)
    py_anf_ms = (time.perf_counter() - t0) * 1e3

    _ = fast_eval_u64(lib, circ_anf, np.arange(N, dtype=np.uint64), n_x_bits=m_bits, seed=42)  # warmup
    t0 = time.perf_counter()
    ph_c, x_ok_c, _, bad_c = fast_eval_u64(lib, circ_anf, np.arange(N, dtype=np.uint64), n_x_bits=m_bits, seed=42)
    c_anf_ms = (time.perf_counter() - t0) * 1e3
    assert x_ok_c and bad_c == 0 and np.allclose(ph_py, ph_c)

    # 2) Benchmark 28,977-input invsqrt Z_POW + CSWAP + HMR_AND kernel (barrel norm + Z_POWs)
    c_zp = KickmixLiteCircuit(num_qubits=40)
    x = list(range(22)); s = list(range(22, 26)); sc = list(range(26, 40))
    barrel_normalize_forward(c_zp, x, s, sc)
    for j in range(16):
        c_zp.z_pow(x[j + 6], 2.0 ** (j - 22))
    barrel_normalize_reverse(c_zp, x, s, sc)

    t0 = time.perf_counter()
    ph2_py, x2_py, a2_py = c_zp.simulate_batch(x_test, n_x_bits=22, seed=59)
    py_29k_ms = (time.perf_counter() - t0) * 1e3

    t0 = time.perf_counter()
    ph2_c, x2_c, a2_c, bad2_c = fast_eval_u64(lib, c_zp, x_test, n_x_bits=22, seed=59)
    c_29k_ms = (time.perf_counter() - t0) * 1e3
    assert x2_py == x2_c == True and a2_py == a2_c == True and bad2_c == 0
    assert np.max(np.abs(ph2_py - ph2_c)) < 1e-12

    return {
        "anf_4096": {"py_ms": round(py_anf_ms, 2), "c11_64lane_ms": round(c_anf_ms, 3), "speedup": round(py_anf_ms / c_anf_ms, 1)},
        "zpow_28977": {"py_ms": round(py_29k_ms, 2), "c11_64lane_ms": round(c_29k_ms, 3), "speedup": round(py_29k_ms / c_29k_ms, 1)},
    }


def build_v30b_q44_minimax(
    k_prefix: int = 7,
    c_frac: int = 29,
    drop_lsbs: int = 1,
    t_bits_c1: int = 14,
    c2_t_bits: int = 5,
) -> KickmixLiteHMRQROM:
    """
    Strictly Q = 44 Chebyshev streaming with EXACT floor-bias compensation into c0[addr]:
    quantizes every bitwise streamed c1_term and c2_term via the EXACT `(coeff * pow2) >> shift`
    formula, then sets c0[addr] so the bin's average/midpoint truncation bias is ZERO!
    """
    c0_raw, c1_mag, c2 = fit_q44_streaming_tables(k_prefix=k_prefix, c_frac=c_frac)
    rem = 21 - k_prefix
    n_sub = 1 << k_prefix
    n_bins = 2 * n_sub

    # Center c0_adj by EXACT integer evaluation of the streamed c1*t + c2*t^2 sum in each bin!
    du_base = [1.0, 2.0]
    t_all = np.arange(1 << rem, dtype=np.int64)
    stride_c = max(1, (1 << rem) // 256)
    t_sub = np.unique(np.concatenate([np.arange(0, 1 << rem, stride_c), [0, (1 << rem) - 1]]))
    step_d = 1 << drop_lsbs
    c0_adj = np.zeros(n_bins, dtype=np.int64)

    for par in (0, 1):
        scale_u = du_base[par]
        du = scale_u / n_sub
        for sub in range(n_sub):
            b_idx = par * n_sub + sub
            lo = scale_u + sub * du
            exact_f = (1.0 / np.sqrt(lo + (t_sub.astype(np.float64) / float(1 << rem)) * du)) * float(1 << c_frac)
            # Evaluate EXACT quantized streamed c1 & c2 contribution at every t_sub!
            q_part = np.zeros(len(t_sub), dtype=np.float64)
            for b in range(rem - t_bits_c1, rem):
                term = int((c1_mag[b_idx] * (1 << b)) >> rem)
                term_s = (term >> drop_lsbs) << drop_lsbs
                q_part -= float(term_s) * ((t_sub >> b) & 1).astype(np.float64)
            for i in range(rem - c2_t_bits, rem):
                dterm = int((c2[b_idx] * (1 << (2 * i))) >> (2 * rem))
                dterm_s = (dterm >> drop_lsbs) << drop_lsbs
                bi = ((t_sub >> i) & 1).astype(np.float64)
                q_part += float(dterm_s) * bi
                for j in range(i + 1, rem):
                    cterm = int((c2[b_idx] * (1 << (i + j + 1))) >> (2 * rem))
                    if cterm <= (1 << drop_lsbs):
                        continue
                    cterm_s = (cterm >> drop_lsbs) << drop_lsbs
                    q_part += float(cterm_s) * bi * ((t_sub >> j) & 1).astype(np.float64)
            diff = exact_f - q_part
            c0_mid = 0.5 * (float(np.min(diff)) + float(np.max(diff)))
            c0_adj[b_idx] = (int(round(c0_mid / float(step_d)))) * step_d

    x = list(range(0, 22))
    s = list(range(22, 26))
    par = 26
    work = list(range(27, 44))
    circ = KickmixLiteHMRQROM(num_qubits=44)

    barrel_normalize_forward(circ, x, s, work[:14])
    circ.cx(x[21], par)
    circ.x(par)
    for j in range(20, -1, -1):
        circ.cswap(par, x[j], x[j + 1])
    circ.x(par)

    addr = x[21 - k_prefix : 21] + [par]
    stream_qrom_phase_term(circ, addr, c0_adj, s, work, c_frac=c_frac, lo_drop=drop_lsbs, sign=1.0, ctrl=None, chunk_w=7)

    for b in range(rem - t_bits_c1, rem):
        term_tbl = (c1_mag * (1 << b)) >> rem
        stream_qrom_phase_term(circ, addr, term_tbl, s, work, c_frac=c_frac, lo_drop=drop_lsbs, sign=-1.0, ctrl=x[b], chunk_w=7)

    c2_lo = rem - c2_t_bits
    p_anc = work[16]
    for i in range(c2_lo, rem):
        diag_tbl = (c2 * (1 << (2 * i))) >> (2 * rem)
        stream_qrom_phase_term(circ, addr, diag_tbl, s, work, c_frac=c_frac, lo_drop=drop_lsbs, sign=1.0, ctrl=x[i], chunk_w=7)
        for j in range(i + 1, rem):
            cross_tbl = (c2 * (1 << (i + j + 1))) >> (2 * rem)
            if int(np.max(cross_tbl)) <= (1 << drop_lsbs):
                continue
            circ.ccx(x[i], x[j], p_anc)
            stream_qrom_phase_term(circ, addr, cross_tbl, s, work[:16], c_frac=c_frac, lo_drop=drop_lsbs, sign=1.0, ctrl=p_anc, chunk_w=6)
            circ.hmr_and_uncompute(x[i], x[j], p_anc)

    circ.x(par)
    for j in range(0, 21):
        circ.cswap(par, x[j], x[j + 1])
    circ.x(par)
    circ.cx(x[21], par)
    barrel_normalize_reverse(circ, x, s, work[:14])
    assert circ.num_qubits == 44
    return circ


def main() -> None:
    lib = load_fast_eval_dll()
    x_test = make_test_inputs(29000)
    print(f"=== BENCHMARK I (invsqrt): v32 C11 64-LANE BENCHMARK & STRICT Q<=44 MINIMAX STREAMING ===")

    c11_bench = benchmark_fast_eval_dll(lib, x_test)
    print(
        f"  [C11 64-lane fast_eval DLL] ANF-4096: py={c11_bench['anf_4096']['py_ms']}ms -> C11={c11_bench['anf_4096']['c11_64lane_ms']}ms ({c11_bench['anf_4096']['speedup']}x) | "
        f"Z_POW-28977: py={c11_bench['zpow_28977']['py_ms']}ms -> C11={c11_bench['zpow_28977']['c11_64lane_ms']}ms ({c11_bench['zpow_28977']['speedup']}x)"
    )

    configs = [
        ("v30_q44_baseline_k6_d2", lambda: build_v30_q44_stream(k_prefix=6, c_frac=29, drop_lsbs=2, t_bits_c1=15, c2_t_bits=12)),
        ("v30b_q44_minimax_k7_d2", lambda: build_v30b_q44_minimax(k_prefix=7, c_frac=29, drop_lsbs=2, t_bits_c1=14, c2_t_bits=6)),
        ("v30b_q44_minimax_k7_d1", lambda: build_v30b_q44_minimax(k_prefix=7, c_frac=29, drop_lsbs=1, t_bits_c1=14, c2_t_bits=6)),
    ]
    results = []
    for label, fn in configs:
        t0 = time.perf_counter()
        circ = fn()
        ph, x_ok, anc_ok = circ.simulate_batch(x_test)
        sc = circ.score_invsqrt(x_test, ph)
        sp = REF_INVSQRT / sc["Q_times_C"] if sc["passed"] else 0.0
        dt = time.perf_counter() - t0
        rec = {
            "arch": label, "Q": sc["Q"], "T": sc["toffolis"], "Z_POW": sc["n_fine_zpow"],
            "C_equiv": round(sc["C_equiv"], 2) if sc["passed"] else None,
            "Q_times_C": round(sc["Q_times_C"], 2) if sc["passed"] else None,
            "speedup": round(sp, 3), "err_log2": round(sc["max_rel_log2"], 3),
            "x_ok": x_ok, "anc_ok": anc_ok, "passed": sc["passed"], "eval_s": round(dt, 2),
        }
        results.append(rec)
        qc_str = f"{sc['Q_times_C']:10,.1f}" if sc["passed"] else "       inf"
        c_str = f"{sc['C_equiv']:7.1f}" if sc["passed"] else "    inf"
        print(
            f"  [{label:24s}] Q={sc['Q']:2d}/44 T={sc['toffolis']:5d} Z={sc['n_fine_zpow']:4d} "
            f"C={c_str} Q*C={qc_str} ({sp:5.2f}x) err=2^{sc['max_rel_log2']:6.2f} x={x_ok} a={anc_ok} PASS={sc['passed']} ({dt:.2f}s)"
        )

    v31_rep_p = ROOT / "iterations" / "v59_invsqrt_v31_report.json"
    v31_best_qc = 179116.9
    if v31_rep_p.exists():
        d31 = json.loads(v31_rep_p.read_text(encoding="utf-8-sig"))
        passing = [r for r in d31.get("results", []) if r.get("passed") and r.get("x_ok") and r.get("anc_ok")]
        if passing:
            v31_best_qc = min(r["Q_times_C"] for r in passing)

    best_v32 = min((r for r in results if r["passed"] and r["x_ok"] and r["anc_ok"]), key=lambda r: r["Q_times_C"], default=None)
    promoted = bool(best_v32 and best_v32["Q_times_C"] < v31_best_qc)
    print(
        f"  [GATE] Strict regression check vs v31 (Q*C={v31_best_qc:,.1f}): "
        f"best Q<=44 PASS is {best_v32['arch'] if best_v32 else 'None'} "
        f"(Q*C={best_v32['Q_times_C'] if best_v32 else 'N/A'}) -> promoted_over_v31={promoted}"
    )

    out_p = ROOT / "iterations" / "v59_invsqrt_v32_report.json"
    out_p.write_text(
        json.dumps({"c11_64lane_benchmark": c11_bench, "v31_best_qc": v31_best_qc, "promoted_over_v31": promoted, "results": results}, indent=2),
        encoding="utf-8",
    )
    print(f"[SAVED] {out_p}")


if __name__ == "__main__":
    main()
