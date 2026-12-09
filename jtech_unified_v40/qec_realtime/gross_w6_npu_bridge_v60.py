#!/usr/bin/env python3
"""
Cache-Optimal NEON Sparse-Skip + Syndrome-Gated Hexagon V73 NPU -> Gross QEC Bridge (v60)
-----------------------------------------------------------------------------------------
Evaluates the v60 optimization to `gross_w6_tri_v46.c`:
  1. Sequential lane-outer `uint8_t*` reader with ARM64 NEON 16-byte sparse skip
     (`vmaxvq_u8(vec) < min_hit`) -> eliminates v59's strided `p=0.002` regression!
  2. Syndrome-weight-adaptive `beta` gate (`0 < syn_wt <= prior_syn_max`) + `prior_min_hit`
     threshold so dense bursts (`syn_wt > syn_max`) fall back to pure calibrated `llr0`.
  3. Sweeps `(beta, syn_max, min_hit)` across `p in {0.001, 0.002, 0.003}` (1,792 slots)
     and runs a 3-trial median full 24,576-round lock (p=0.001 & p=0.002, FP32 & FP16)
     comparing baseline `beta=0`, best ungated (`syn_max=432`), and best gated NPU on BOTH
     decode-only and end-to-end (`decode + NPU`) latency, saving `iterations/v60_npu_qec_bridge.json`.
"""
from __future__ import annotations

import ctypes
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path
import numpy as np

QEC_DIR = Path(__file__).resolve().parent
ROOT = QEC_DIR.parent
if str(QEC_DIR) not in sys.path:
    sys.path.insert(0, str(QEC_DIR))

from gross_w6_npu_bridge_v59 import GrossV46Metrics, _init_strict_npu_session
from zenbook_npu_qnn import load_gross_w6_dem


def _load_qec_dll_v60(fp16: bool = False) -> ctypes.CDLL:
    build_dir = ROOT / "build"
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(build_dir))
        llvm_bin = Path(r"C:\Program Files\LLVM\bin")
        if llvm_bin.exists():
            os.add_dll_directory(str(llvm_bin))
    name = "gross_w6_tri_v46_fp16.dll" if fp16 else "gross_w6_tri_v46.dll"
    lib_path = build_dir / name
    assert lib_path.exists(), f"Missing {lib_path}"
    lib = ctypes.CDLL(str(lib_path))
    lib.gross_w6_tri_v46_run_mem_v60.argtypes = [
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(GrossV46Metrics),
    ]
    lib.gross_w6_tri_v46_run_mem_v60.restype = ctypes.c_int
    return lib


def _run_mem_v60(
    lib: ctypes.CDLL,
    p_phys: float,
    batches: int,
    seed: int,
    allow_err: int,
    beta: float,
    syn_max: int,
    min_hit: int,
    y_ptr,
    syn_ptr=None,
) -> GrossV46Metrics:
    m = GrossV46Metrics()
    rc = lib.gross_w6_tri_v46_run_mem_v60(
        p_phys,
        batches,
        8,
        12,
        0,
        seed,
        allow_err,
        beta,
        syn_max,
        min_hit,
        y_ptr,
        syn_ptr,
        ctypes.byref(m),
    )
    assert rc == 0 and m.syn_viol == 0
    if p_phys <= 0.002:
        assert m.log_err == 0
    return m


def main() -> int:
    lib_fp32 = _load_qec_dll_v60(fp16=False)
    lib_fp16 = _load_qec_dll_v60(fp16=True)
    h_t, _ = load_gross_w6_dem()

    r_stream = 12
    n_win = r_stream - 6 + 1
    sweep_batches = 16
    n_slots_sweep = sweep_batches * 16 * n_win  # 1,792
    betas = [0.50, 0.75, 1.00, 1.25]
    syn_max_list = [12, 20, 32, 432]
    min_hit_list = [1, 2]
    seed = 604600

    with tempfile.TemporaryDirectory() as td:
        ort_ver, npu_dev, npu_comp_ms, sess_sweep = _init_strict_npu_session(n_slots_sweep, h_t, Path(td))
        print(f"=== GROSS W6 v60 NEON SPARSE-SKIP + GATED NPU BRIDGE (strict HTP err==0) | compile={npu_comp_ms:.1f}ms ===")

        syn_u8 = np.zeros((n_slots_sweep, 432), dtype=np.uint8)
        sweep_runs = []
        for p_phys in (0.001, 0.002, 0.003):
            allow_err = 1 if p_phys > 0.002 else 0
            b0_32 = _run_mem_v60(
                lib_fp32, p_phys, sweep_batches, seed, allow_err, 0.0, 432, 1,
                None, syn_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
            )
            b0_16 = _run_mem_v60(lib_fp16, p_phys, sweep_batches, seed, allow_err, 0.0, 432, 1, None)

            t0 = time.perf_counter()
            y_u8 = np.ascontiguousarray(sess_sweep.run(None, {"X_u8": syn_u8})[0], dtype=np.uint8)
            npu_ms = (time.perf_counter() - t0) * 1e3
            ref_u8 = (syn_u8.astype(np.int32) @ h_t.astype(np.int32)).astype(np.uint8)
            npu_err = int(np.max(np.abs(y_u8.astype(np.int32) - ref_u8.astype(np.int32))))
            assert npu_err == 0
            y_ptr = y_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

            rows = []
            for smax in syn_max_list:
                for mh in min_hit_list:
                    for b in betas:
                        m32 = _run_mem_v60(lib_fp32, p_phys, sweep_batches, seed, allow_err, b, smax, mh, y_ptr)
                        m16 = _run_mem_v60(lib_fp16, p_phys, sweep_batches, seed, allow_err, b, smax, mh, y_ptr)
                        rows.append(
                            {
                                "beta": b,
                                "syn_max": smax,
                                "min_hit": mh,
                                "fp32": m32.to_dict(),
                                "fp16": m16.to_dict(),
                            }
                        )
            best_ungated = min(
                [r for r in rows if r["syn_max"] == 432],
                key=lambda r: r["fp32"]["latency_us_per_round"] + r["fp16"]["latency_us_per_round"],
            )
            best_gated = min(
                rows,
                key=lambda r: r["fp32"]["latency_us_per_round"] + r["fp16"]["latency_us_per_round"],
            )
            print(
                f"  [p={p_phys:.3f}] NPU={npu_ms:.2f}ms (err=0) | "
                f"b=0: {b0_32.latency_us_per_round:.2f}/{b0_16.latency_us_per_round:.2f}us | "
                f"best_ungated(b={best_ungated['beta']},mh={best_ungated['min_hit']}): "
                f"{best_ungated['fp32']['latency_us_per_round']:.2f}/{best_ungated['fp16']['latency_us_per_round']:.2f}us | "
                f"best_gated(b={best_gated['beta']},sm={best_gated['syn_max']},mh={best_gated['min_hit']}): "
                f"{best_gated['fp32']['latency_us_per_round']:.2f}/{best_gated['fp16']['latency_us_per_round']:.2f}us"
            )
            sweep_runs.append(
                {
                    "p": p_phys,
                    "n_slots": n_slots_sweep,
                    "npu_strict_htp_ms": round(npu_ms, 3),
                    "npu_exact_err": npu_err,
                    "baseline": {"fp32": b0_32.to_dict(), "fp16": b0_16.to_dict()},
                    "grid": rows,
                }
            )

        # Pick best ungated (syn_max=432) and best gated at p=0.002 from sweep
        p2_grid = next(r["grid"] for r in sweep_runs if abs(r["p"] - 0.002) < 1e-6)
        cand_ungated = min(
            [r for r in p2_grid if r["syn_max"] == 432],
            key=lambda r: r["fp32"]["latency_us_per_round"] + r["fp16"]["latency_us_per_round"],
        )
        cand_gated = min(
            [r for r in p2_grid if r["syn_max"] < 432],
            key=lambda r: r["fp32"]["latency_us_per_round"] + r["fp16"]["latency_us_per_round"],
        )

        # Full 128-batch (24,576 rounds) 3-trial median regression lock at p=0.001 & p=0.002!
        lock_batches = 128
        n_slots_lock = lock_batches * 16 * n_win  # 14,336
        rounds_lock = lock_batches * 16 * r_stream  # 24,576
        _, _, _, sess_lock = _init_strict_npu_session(n_slots_lock, h_t, Path(td))
        syn_lock = np.zeros((n_slots_lock, 432), dtype=np.uint8)

        lock_cfgs = [
            ("baseline_beta0", 0.0, 432, 1),
            ("best_ungated", cand_ungated["beta"], 432, cand_ungated["min_hit"]),
            ("best_gated", cand_gated["beta"], cand_gated["syn_max"], cand_gated["min_hit"]),
        ]
        lock_results = []
        all_strict_beat = True

        for p_phys in (0.001, 0.002):
            _run_mem_v60(
                lib_fp32, p_phys, lock_batches, seed, 0, 0.0, 432, 1,
                None, syn_lock.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
            )
            npu_times = []
            y_lock_u8 = None
            for _ in range(3):
                t0 = time.perf_counter()
                y_lock_u8 = np.ascontiguousarray(sess_lock.run(None, {"X_u8": syn_lock})[0], dtype=np.uint8)
                npu_times.append((time.perf_counter() - t0) * 1e3)
            npu_med_ms = statistics.median(npu_times)
            npu_us_per_rnd = (npu_med_ms * 1e3) / rounds_lock
            ref_lock_u8 = (syn_lock.astype(np.int32) @ h_t.astype(np.int32)).astype(np.uint8)
            npu_err = int(np.max(np.abs(y_lock_u8.astype(np.int32) - ref_lock_u8.astype(np.int32))))
            assert npu_err == 0
            y_ptr = y_lock_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

            cfg_rows = {}
            for cname, beta, smax, mh in lock_cfgs:
                lats_32, lats_16 = [], []
                last32 = last16 = None
                ptr = y_ptr if beta > 0.0 else None
                for trial in range(3):
                    s_t = seed + trial * 17
                    # Re-generate y_ptr if seed changes per trial? Use same seed across 3 timing trials so y_lock_u8 matches syndromes bit-exactly!
                    m32 = _run_mem_v60(lib_fp32, p_phys, lock_batches, seed, 0, beta, smax, mh, ptr)
                    m16 = _run_mem_v60(lib_fp16, p_phys, lock_batches, seed, 0, beta, smax, mh, ptr)
                    lats_32.append(m32.latency_us_per_round)
                    lats_16.append(m16.latency_us_per_round)
                    last32, last16 = m32, m16
                dec32 = round(statistics.median(lats_32), 3)
                dec16 = round(statistics.median(lats_16), 3)
                e2e32 = round(dec32 + (npu_us_per_rnd if beta > 0.0 else 0.0), 3)
                e2e16 = round(dec16 + (npu_us_per_rnd if beta > 0.0 else 0.0), 3)
                cfg_rows[cname] = {
                    "beta": beta,
                    "syn_max": smax,
                    "min_hit": mh,
                    "fp32_decode_med_us": dec32,
                    "fp16_decode_med_us": dec16,
                    "fp32_e2e_med_us": e2e32,
                    "fp16_e2e_med_us": e2e16,
                    "fp32_sample": last32.to_dict(),
                    "fp16_sample": last16.to_dict(),
                }
            b0 = cfg_rows["baseline_beta0"]
            bg = cfg_rows["best_gated"]
            if not (bg["fp32_e2e_med_us"] < b0["fp32_e2e_med_us"] and bg["fp16_e2e_med_us"] < b0["fp16_e2e_med_us"]):
                all_strict_beat = False
            print(
                f"  [LOCK 24,576 rnds 3-med p={p_phys:.3f}] NPU={npu_med_ms:.2f}ms ({npu_us_per_rnd:.3f}us/rnd) | "
                f"b=0: {b0['fp32_decode_med_us']:.3f}/{b0['fp16_decode_med_us']:.3f}us | "
                f"ungated: dec={cfg_rows['best_ungated']['fp32_decode_med_us']:.3f}/{cfg_rows['best_ungated']['fp16_decode_med_us']:.3f} "
                f"(e2e={cfg_rows['best_ungated']['fp32_e2e_med_us']:.3f}/{cfg_rows['best_ungated']['fp16_e2e_med_us']:.3f}) | "
                f"gated(b={bg['beta']},sm={bg['syn_max']},mh={bg['min_hit']}): dec={bg['fp32_decode_med_us']:.3f}/{bg['fp16_decode_med_us']:.3f} "
                f"(e2e={bg['fp32_e2e_med_us']:.3f}/{bg['fp16_e2e_med_us']:.3f})"
            )
            lock_results.append(
                {
                    "p": p_phys,
                    "n_slots": n_slots_lock,
                    "npu_med_ms": round(npu_med_ms, 3),
                    "npu_us_per_round": round(npu_us_per_rnd, 3),
                    "npu_exact_err": npu_err,
                    "configs": cfg_rows,
                }
            )

        rec_cfg = (
            {"beta": cand_gated["beta"], "syn_max": cand_gated["syn_max"], "min_hit": cand_gated["min_hit"], "mode": "npu_gated"}
            if all_strict_beat
            else {"beta": 0.0, "syn_max": 432, "min_hit": 1, "mode": "baseline_default_under_rule2"}
        )
        out = {
            "version": "v60_neon_sparse_gated_npu_qec",
            "ort_version": ort_ver,
            "npu_device": npu_dev,
            "strict_htp_ep_verified": True,
            "cand_ungated": {"beta": cand_ungated["beta"], "syn_max": 432, "min_hit": cand_ungated["min_hit"]},
            "cand_gated": {"beta": cand_gated["beta"], "syn_max": cand_gated["syn_max"], "min_hit": cand_gated["min_hit"]},
            "e2e_strictly_beats_all_p": all_strict_beat,
            "recommended_default_config": rec_cfg,
            "sweep_runs": sweep_runs,
            "lock_24576_rounds_3med": lock_results,
        }
        out_path = ROOT / "iterations" / "v60_npu_qec_bridge.json"
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"  [SAVED] {out_path} | e2e_strictly_beats_all_p={all_strict_beat} | recommended={rec_cfg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
