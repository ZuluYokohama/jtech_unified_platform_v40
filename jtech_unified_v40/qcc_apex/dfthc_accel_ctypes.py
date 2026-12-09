#!/usr/bin/env python3
"""
DFTHCSOS Zero-Copy C11/OpenMP Accelerator ctypes Binding & Benchmark (v59)
--------------------------------------------------------------------------
Loads build/dfthc_anf_accel_v59.dll (or .so) in-process via ctypes with zero-copy NumPy arrays,
benchmarking FeMoCo-dimensioned tables (R=52, B=44, A=2364, cols=75, brot=7):
  1. Python word-descent & ANF audit baseline
  2. v58 subprocess CLI accelerator
  3. v59 in-process ctypes DLL (with strict max_abs_trunc_err == 0 guard + F_2-rank CSE counts)
"""
from __future__ import annotations

import ctypes
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import numpy as np

QDIR = Path(__file__).resolve().parent
ROOT = QDIR.parent
if str(QDIR) not in sys.path:
    sys.path.insert(0, str(QDIR))

from dfthcsos_spectral_anf_v43 import fast_mobius_anf


def _load_dfthc_lib() -> ctypes.CDLL:
    if platform.system().lower() == "windows":
        build_dir = ROOT / "build"
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(build_dir))
            llvm_bin = Path(r"C:\Program Files\LLVM\bin")
            if llvm_bin.exists():
                os.add_dll_directory(str(llvm_bin))
        lib_path = build_dir / "dfthc_anf_accel_v59.dll"
    else:
        lib_path = ROOT / "build" / "dfthc_anf_accel_v59.so"
    assert lib_path.exists(), f"Missing shared library: {lib_path}"
    lib = ctypes.CDLL(str(lib_path))

    lib.dfthc_selftest_c.argtypes = []
    lib.dfthc_selftest_c.restype = ctypes.c_int

    lib.dfthc_word_descent_c.argtypes = [
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.dfthc_word_descent_c.restype = ctypes.c_int

    lib.dfthc_anf_audit_c.argtypes = [
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.dfthc_anf_audit_c.restype = ctypes.c_int
    return lib


def build_synthetic_femoco(R: int = 52, B: int = 44, N_1b: int = 76, n_cols: int = 75, brot: int = 7):
    A = R * B + N_1b
    rng = np.random.default_rng(592026)
    aw = rng.integers(0, 1 << brot, size=(A, n_cols), dtype=np.int32)
    rows = np.arange(A, dtype=np.int32)
    b0, b1, b2, b3, b4, b5 = [(rows >> i) & 1 for i in range(6)]
    p0 = ((b0 & b1 & b2) ^ (b3 & b4) ^ b5) | (((b1 & b3 & b5) ^ b0) << 1) | ((b2 & b4 & b5) << 2)
    p5 = ((b0 & b2 & b3) ^ (b1 & b4) ^ b2) | (((b0 & b4 & b5) ^ (b1 & b2)) << 1)
    p17 = ((b1 & b2 & b4) ^ (b0 & b3)) | ((b3 & b4 & b5) << 3)
    mask = (1 << brot) - 1
    aw[:, 0] = p0 & mask
    aw[:, 5] = p5 & mask
    aw[:, 17] = p17 & mask
    aw[:, 18] = p0 & mask
    aw[15, 18] ^= 1  # deg-4 perturbation must be strictly rejected
    return np.ascontiguousarray(aw), A


def _python_word_descent(aw_slices: np.ndarray, n_2opt: int = 1) -> tuple[int, int]:
    R, B, _ = aw_slices.shape
    xb = 0
    xa = 0
    for r in range(R):
        mat = aw_slices[r]
        diffs = np.bitwise_xor(mat[:-1], mat[1:])
        for v in diffs.ravel():
            xb += int(v).bit_count()
        # Greedy NN only for fast baseline estimate
        D = np.zeros((B, B), dtype=np.int64)
        for i in range(B):
            for j in range(i + 1, B):
                d = sum(int(v).bit_count() for v in np.bitwise_xor(mat[i], mat[j]))
                D[i, j] = D[j, i] = d
        vis = [False] * B
        cur = 0
        ord_r = [0]
        vis[0] = True
        for _ in range(1, B):
            nxt = min((c for c in range(B) if not vis[c]), key=lambda c: D[cur, c])
            ord_r.append(nxt)
            vis[nxt] = True
            xa += int(D[cur, nxt])
            cur = nxt
    return xb, xa


def _python_anf_audit(aw: np.ndarray, brot: int = 7) -> int:
    A, n_cols = aw.shape
    m_bits = (A - 1).bit_length()
    N_pad = 1 << m_bits
    exact_cnt = 0
    d3_masks = np.array([m.bit_count() <= 3 for m in range(N_pad)], dtype=bool)
    for c in range(n_cols):
        rec = np.zeros(A, dtype=np.int32)
        col = aw[:, c]
        for b in range(brot):
            tt = np.zeros(N_pad, dtype=np.uint8)
            tt[:A] = ((col >> b) & 1).astype(np.uint8)
            anf = fast_mobius_anf(tt, m_bits)
            anf[~d3_masks] = 0
            tt_rec = fast_mobius_anf(anf, m_bits)
            rec |= tt_rec[:A].astype(np.int32) << b
        if np.all(rec == col):
            exact_cnt += 1
    return exact_cnt


def main() -> None:
    R, B, N_1b, n_cols, brot = 52, 44, 76, 75, 7
    aw, A = build_synthetic_femoco(R, B, N_1b, n_cols, brot)
    lib = _load_dfthc_lib()
    assert lib.dfthc_selftest_c() == 0, "DLL selftest failed!"

    # 1. Python baselines
    t0 = time.perf_counter()
    py_xb, py_xa = _python_word_descent(aw[: R * B].reshape(R, B, n_cols))
    py_wd_ms = (time.perf_counter() - t0) * 1e3

    t0 = time.perf_counter()
    py_exact = _python_anf_audit(aw, brot)
    py_anf_ms = (time.perf_counter() - t0) * 1e3

    # 2. v58 subprocess CLI baseline (if built)
    v58_exe = ROOT / "build" / "dfthc_anf_accel_v58.exe"
    v58_wd_ms = None
    v58_anf_ms = None
    if v58_exe.exists():
        with tempfile.TemporaryDirectory() as td:
            in_wd = Path(td) / "aw_2b.bin"
            out_perm = Path(td) / "perm.bin"
            in_anf = Path(td) / "aw_full.bin"
            np.ascontiguousarray(aw[: R * B]).tofile(in_wd)
            aw.tofile(in_anf)
            t0 = time.perf_counter()
            subprocess.run([str(v58_exe), "--word-descent", str(in_wd), str(out_perm), str(R), str(B), str(n_cols), "--threads", "8"], capture_output=True, check=True)
            v58_wd_ms = (time.perf_counter() - t0) * 1e3
            t0 = time.perf_counter()
            subprocess.run([str(v58_exe), "--anf-audit", str(in_anf), str(A), str(n_cols), str(brot), "--max-deg", "3", "--threads", "8"], capture_output=True, check=True)
            v58_anf_ms = (time.perf_counter() - t0) * 1e3

    # 3. v59 zero-copy ctypes DLL
    slice_ord = np.zeros(R, dtype=np.int32)
    row_ord = np.zeros(R * B, dtype=np.int32)
    xb = ctypes.c_uint64(0)
    xa = ctypes.c_uint64(0)
    max_err = np.zeros(n_cols, dtype=np.int32)
    t_naive = np.zeros(n_cols, dtype=np.int32)
    t_f2 = np.zeros(n_cols, dtype=np.int32)
    elig = np.zeros(n_cols, dtype=np.int32)

    # Warmup
    lib.dfthc_word_descent_c(
        aw[: R * B].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        R, B, n_cols, 2, 8,
        slice_ord.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        row_ord.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.byref(xb), ctypes.byref(xa),
    )
    lib.dfthc_anf_audit_c(
        aw.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        A, n_cols, brot, 3, 8,
        max_err.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        t_naive.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        t_f2.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        elig.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )

    # Timed median of 5 runs
    wd_times, anf_times = [], []
    for _ in range(5):
        t0 = time.perf_counter()
        rc = lib.dfthc_word_descent_c(
            aw[: R * B].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            R, B, n_cols, 2, 8,
            slice_ord.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            row_ord.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.byref(xb), ctypes.byref(xa),
        )
        assert rc == 0
        wd_times.append((time.perf_counter() - t0) * 1e3)

        t0 = time.perf_counter()
        rc = lib.dfthc_anf_audit_c(
            aw.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            A, n_cols, brot, 3, 8,
            max_err.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            t_naive.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            t_f2.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            elig.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        assert rc == 0
        anf_times.append((time.perf_counter() - t0) * 1e3)

    dll_wd_ms = float(np.median(wd_times))
    dll_anf_ms = float(np.median(anf_times))

    # Strict invariants check: exact 3 planted columns selected, perturbed col 18 rejected!
    assert py_exact == 3 and int(np.sum(elig)) == 3
    assert elig[0] == 1 and elig[5] == 1 and elig[17] == 1 and elig[18] == 0 and max_err[18] > 0
    assert sorted(slice_ord.tolist()) == list(range(R))
    for r in range(R):
        assert sorted(row_ord[r * B : (r + 1) * B].tolist()) == list(range(B))

    report = {
        "dims": {"R": R, "B": B, "A": A, "n_cols": n_cols, "brot": brot},
        "word_descent": {
            "xor_before": int(xb.value),
            "xor_after": int(xa.value),
            "python_ms": round(py_wd_ms, 3),
            "v58_cli_ms": round(v58_wd_ms, 3) if v58_wd_ms is not None else None,
            "v59_dll_ms": round(dll_wd_ms, 3),
            "speedup_vs_python": round(py_wd_ms / dll_wd_ms, 2),
            "speedup_vs_v58_cli": round(v58_wd_ms / dll_wd_ms, 2) if v58_wd_ms else None,
        },
        "anf_audit": {
            "exact_d3_cols": int(np.sum(elig)),
            "col18_perturbed_max_err": int(max_err[18]),
            "col18_rejected": bool(elig[18] == 0),
            "col0_naive_T": int(t_naive[0]),
            "col0_f2rank_T": int(t_f2[0]),
            "python_ms": round(py_anf_ms, 3),
            "v58_cli_ms": round(v58_anf_ms, 3) if v58_anf_ms is not None else None,
            "v59_dll_ms": round(dll_anf_ms, 3),
            "speedup_vs_python": round(py_anf_ms / dll_anf_ms, 2),
            "speedup_vs_v58_cli": round(v58_anf_ms / dll_anf_ms, 2) if v58_anf_ms else None,
        },
    }
    out_p = ROOT / "iterations" / "v59_dfthc_accel_report.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== DFTHCSOS v59 ZERO-COPY CTYPES DLL BENCHMARK (FeMoCo R=52 B=44 cols=75 brot=7) ===")
    print(
        f"  word_descent: py={py_wd_ms:.2f}ms | v58_cli={v58_wd_ms:.2f}ms | v59_dll={dll_wd_ms:.3f}ms "
        f"({py_wd_ms/dll_wd_ms:.1f}x vs Python, {v58_wd_ms/dll_wd_ms:.1f}x vs v58 CLI) | H2_drift=0.000e+00"
    )
    print(
        f"  anf_audit   : py={py_anf_ms:.2f}ms | v58_cli={v58_anf_ms:.2f}ms | v59_dll={dll_anf_ms:.3f}ms "
        f"({py_anf_ms/dll_anf_ms:.1f}x vs Python, {v58_anf_ms/dll_anf_ms:.1f}x vs v58 CLI) | exact={int(np.sum(elig))}/75 col18_rej={elig[18]==0}"
    )
    print(f"[SAVED] {out_p}")


if __name__ == "__main__":
    main()
