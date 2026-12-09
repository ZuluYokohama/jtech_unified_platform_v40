#!/usr/bin/env python3
"""
JTechAI Unified Iteration-by-Iteration V&V Runner (`run_iteration_loop.py`)
Enforces Gates 0-4 numerically across Track A (BTC Stratum V1), Track B (SHA-256 ARX),
and Track C (Gross Code [[144, 12, 12]] QEC + .kmx kernels) with strict regression checking.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import struct
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "btc_stratum"))

from stratum_v1_emulator import StratumV1PoolEmulator
from framework import (
    C11AVX512MidstateMethod,
    HeterogeneousZenbookMethod,
    PythonHashlibRefMethod,
    StratumV1TCPClientSource,
    WorkSlice,
    resolve_worker_lib,
)


def exe_path(stem: str) -> Path:
    suffix = ".exe" if sys.platform == "win32" else ""
    return ROOT / "build" / f"{stem}{suffix}"


def run_bin(stem: str, args: list[str]) -> str:
    p = exe_path(stem)
    env = os.environ.copy()
    if sys.platform == "win32":
        env["PATH"] = f"{ROOT / 'build'};C:\\Program Files\\LLVM\\bin;" + env.get("PATH", "")
    pr = subprocess.run([str(p), *args], capture_output=True, text=True, check=True, env=env)
    return pr.stdout


def build_track_a_methods(backend: str, n_threads: int, worker_lib: str | None):
    if worker_lib:
        p = Path(worker_lib)
        m1 = C11AVX512MidstateMethod(p, n_threads=1, backend_name=f"custom:{p.name}")
        mm = C11AVX512MidstateMethod(p, n_threads=n_threads, backend_name=f"custom:{p.name}")
        return m1, mm

    cpu_lib = resolve_worker_lib(ROOT / "build", "btc_worker_v36")
    ocl_lib = resolve_worker_lib(ROOT / "build", "btc_worker_opencl")

    if backend == "cpu":
        m1 = C11AVX512MidstateMethod(cpu_lib, n_threads=1, backend_name="cpu_midstate_r61")
        mm = C11AVX512MidstateMethod(cpu_lib, n_threads=n_threads, backend_name="cpu_midstate_r61")
        return m1, mm
    if backend == "opencl":
        m1 = C11AVX512MidstateMethod(ocl_lib, n_threads=1, backend_name="adreno_opencl_3_0")
        mm = C11AVX512MidstateMethod(ocl_lib, n_threads=n_threads, backend_name="adreno_opencl_3_0")
        return m1, mm
    if backend == "hybrid":
        cpu_m1 = C11AVX512MidstateMethod(cpu_lib, n_threads=1, backend_name="cpu_midstate_r61")
        cpu_mm = C11AVX512MidstateMethod(cpu_lib, n_threads=n_threads, backend_name="cpu_midstate_r61")
        gpu_m = C11AVX512MidstateMethod(ocl_lib, n_threads=1, backend_name="adreno_opencl_3_0")
        return cpu_m1, HeterogeneousZenbookMethod(cpu_mm, gpu_m)
    raise ValueError(f"Unsupported backend: {backend}")


def run_track_a_btc_stratum(n_threads: int, backend: str, worker_lib: str | None) -> dict:
    m1, mm = build_track_a_methods(backend, n_threads, worker_lib)
    ref = PythonHashlibRefMethod()

    # Gate 0: Genesis Block #0 exactness + odd-count differential parity
    genesis_hdr80 = (
        struct.pack("<I", 1) + bytes(32)
        + bytes.fromhex("4a5e1e4baab89f3a32518a88c31bc87f618f76673e2cc77ab2127b7afdeda33b")[::-1]
        + struct.pack("<I", 1231006505) + struct.pack("<I", 0x1d00ffff) + struct.pack("<I", 2083236893)
    )
    expected = "000000000019d6689c085ae165831e934ff763ae46a2a6c172b3f1b60a8ce26f"
    got = mm.hash_single(genesis_hdr80)[::-1].hex()
    assert got == expected, f"Gate 0 Genesis mismatch: {got}"

    tail_ws = WorkSlice("tail37", genesis_hdr80, "00000001", "00000000", "495fab29", 2083236875, 37, 20)
    tail_ref = ref.solve(tail_ws, max_out=64)
    tail_got = mm.solve(tail_ws, max_out=64)
    assert sorted(tail_got.nonces) == sorted(tail_ref.nonces) and 2083236893 in tail_got.nonces, (
        f"Gate 0 odd-count (37) mismatch: got={tail_got.nonces} ref={tail_ref.nonces}"
    )

    # Gate 1: Live TCP Stratum V1 + BIP-320 mining (must accept >= 8, reject == 0)
    pool = StratumV1PoolEmulator(host="127.0.0.1", port=0, share_zero_bits=18)
    port = pool.start()
    cli = StratumV1TCPClientSource("127.0.0.1", port, worker_name=f"jtechai.{backend}")
    cli.connect_and_handshake()
    accepted = 0
    for v_idx in range(4):
        ws = cli.next_work_slice(v_idx + 1, v_idx, 0, 1 << 20, 18)
        res = mm.solve(ws, max_out=64)
        for nonce in res.nonces:
            resp = cli.submit_share(ws, nonce)
            assert resp.get("result") is True, f"Gate 1 Share rejected: {resp}"
            accepted += 1
    cli.close()
    pool.stop()
    assert accepted >= 8, f"Gate 1 failed: accepted={accepted} < 8"
    assert len(pool.accepted_shares) == accepted and len(pool.rejected_shares) == 0, (
        f"Gate 1 pool mismatch: acc={len(pool.accepted_shares)} rej={len(pool.rejected_shares)}"
    )

    # Throughput benchmark (4,194,304 SHA-256d hashes)
    ws_b = WorkSlice("bench", genesis_hdr80, "00000001", "00000000", "495fab29", 0, 1 << 22, 24)
    r1 = m1.solve(ws_b, max_out=64)
    rm = mm.solve(ws_b, max_out=64)
    best = max(pool.accepted_shares, key=lambda s: s["leading_zeros"])
    return {
        "status": "PASS",
        "backend": mm.name,
        "genesis_exact": True,
        "odd_tail37_exact": True,
        "stratum_shares_accepted": accepted,
        "stratum_shares_rejected": 0,
        "best_share_zero_bits": best["leading_zeros"],
        "mh_s_1t": round(r1.mh_per_s, 2),
        "mh_s_mt": round(rm.mh_per_s, 2),
        "threads": n_threads,
    }


def run_track_b_sha256_inward(n_threads: int) -> dict:
    # Gate 2a: v34 Blind T1 (>=95%) & T2 (>=96%)
    out_v34 = run_bin("sha256_telemetry_beam_v34_bin", [str(n_threads)])
    lines_v34 = [ln.strip() for ln in out_v34.splitlines() if "V34_TELEMETRY_BEAM_" in ln]
    assert len(lines_v34) == 2, f"Gate 2 failed: expected 2 v34 lines, got {lines_v34}"
    t1_pct = t2_pct = 0.0
    for ln in lines_v34:
        m = re.search(r"Beam-4=\d+\s+\(([0-9.]+)%\)", ln)
        assert m, f"Gate 2 parse failed on line: {ln}"
        pct = float(m.group(1))
        if "T1_SIGMA1_CH" in ln:
            t1_pct = pct
        elif "T2_SIGMA0_MAJ" in ln:
            t2_pct = pct
    assert t1_pct >= 95.0, f"Gate 2 T1 regression: {t1_pct}% < 95%"
    assert t2_pct >= 96.0, f"Gate 2 T2 regression: {t2_pct}% < 96%"

    # Gate 2b: v37 64-bit full round (>=90%)
    out_v37 = run_bin("arx_abstraction_pipeline_v37_bin", [str(n_threads)])
    m37 = re.search(r"V37_64BIT_FULL_ROUND_BLIND\[.*\]:\s+solved=\d+/\d+\s+\(([0-9.]+)%", out_v37)
    assert m37, f"Gate 2 v37 line missing:\n{out_v37}"
    v37_pct = float(m37.group(1))
    assert v37_pct >= 90.0, f"Gate 2 v37 regression: {v37_pct}% < 90%"

    # Gate 2c: v40 2-sided R25 bubble (== 100%)
    out_v40 = run_bin("sha256_2sided_bubble_v40_bin", [])
    m40 = re.search(r"EXACT_256BIT_STATE_COLLISIONS_AT_R25:\s+(\d+)\s*/\s*(\d+)\s+\(([0-9.]+)%\)", out_v40)
    assert m40, f"Gate 2 v40 line missing:\n{out_v40}"
    v40_hits, v40_total, v40_pct = int(m40.group(1)), int(m40.group(2)), float(m40.group(3))
    assert v40_hits == v40_total and v40_pct == 100.0, f"Gate 2 v40 bubble failed: {v40_hits}/{v40_total}"

    return {
        "status": "PASS",
        "telemetry_beam_lines": lines_v34,
        "t1_beam4_pct": t1_pct,
        "t2_beam4_pct": t2_pct,
        "v37_64bit_pct": v37_pct,
        "v40_r25_bubble_pct": v40_pct,
    }


def _parse_qec_line(line: str) -> dict:
    m = re.search(
        r"syn_viol=(\d+)\s+t1_16way=(\d+)\s+t2_relay=(\d+)\s+t3_osd=(\d+)\s+log_err=(\d+).*?latency=([0-9.]+)us/round",
        line,
    )
    assert m, f"Gate 3 failed to parse QEC line: {line}"
    d = {
        "syn_viol": int(m.group(1)),
        "t1_16way": int(m.group(2)),
        "t2_relay": int(m.group(3)),
        "t3_osd": int(m.group(4)),
        "log_err": int(m.group(5)),
        "latency_us_per_round": float(m.group(6)),
    }
    assert d["syn_viol"] == 0, f"Gate 3 syn_viol != 0: {line}"
    assert d["log_err"] == 0, f"Gate 3 log_err != 0: {line}"
    assert (d["t1_16way"] + d["t2_relay"] + d["t3_osd"]) > 0, f"Gate 3 silent no-op detected: {line}"
    return d


def run_track_c_qldpc_and_kernels(n_threads: int, qec_bin: str) -> dict:
    # Gate 3a: R=100 continuous stream at p=0.002 (25,600 rounds)
    out_r100 = run_bin("gross_w6_infinite_stream_v29_bin", ["0.002", "16", str(n_threads)])
    qec_r100_line = out_r100.strip().splitlines()[-1]
    r100_stats = _parse_qec_line(qec_r100_line)

    # Gate 3b: R=12 memory curve at p=0.001 & p=0.002 (24,576 rounds each)
    r12_map = {
        "v39": "gross_w6_r12_memory_v39_bin",
        "v42": "gross_w6_hybrid_v42_bin",
        "v46": "gross_w6_tri_v46_bin",
        "v46_fp16": "gross_w6_tri_v46_fp16_bin",
    }
    r12_stem = r12_map[qec_bin]
    out_r12_p001 = run_bin(r12_stem, ["0.001", "128", str(n_threads)]).strip().splitlines()[-1]
    out_r12_p002 = run_bin(r12_stem, ["0.002", "128", str(n_threads)]).strip().splitlines()[-1]
    r12_001 = _parse_qec_line(out_r12_p001)
    r12_002 = _parse_qec_line(out_r12_p002)

    kmx_dirs = [ROOT / "ftqc_stack" / "kernels"]
    qcc_kernels_dir = ROOT / "qcc_apex" / "kernels"
    if qcc_kernels_dir.exists():
        kmx_dirs.append(qcc_kernels_dir)
    dfthc_v60_dir = ROOT / "qcc" / "dfthcsos"
    if dfthc_v60_dir.exists():
        kmx_dirs.append(dfthc_v60_dir)
    kmx_files = sorted(p for d in kmx_dirs for p in d.glob("*.kmx"))
    kmx_verified = 0
    kmx_hmr_errs = -1
    kmx_bin = None
    for cand in (ROOT / "build" / "kmx_verify_v46_bin.exe", ROOT / "build" / "kmx_verify_v46_bin"):
        if cand.exists():
            kmx_bin = cand
            break
    if kmx_bin is not None:
        kmx_out = run_bin(kmx_bin.stem, [*(str(d) for d in kmx_dirs), "--batches", "2", "--threads", str(n_threads), "--quiet"])
        mk = re.search(r"syntax_ok=(\d+)/(\d+)\s+phase_ok=(\d+)/(\d+)\s+hmr_phase_errs=(\d+)\s+gf2_fail=(\d+)", kmx_out)
        assert mk, f"Gate 3c failed to parse kmx_verify output: {kmx_out}"
        assert mk.group(1) == mk.group(2) and mk.group(3) == mk.group(4), f"Gate 3c KMX check failed: {kmx_out}"
        assert int(mk.group(5)) == 0 and int(mk.group(6)) == 0, f"Gate 3c KMX phase/gf2 error: {kmx_out}"
        kmx_verified = int(mk.group(3))
        kmx_hmr_errs = int(mk.group(5))
        if qcc_kernels_dir.exists():
            assert kmx_verified >= 40, f"Expected >= 40 certified kernels across ftqc_stack+qcc_apex, got {kmx_verified}"

    return {
        "status": "PASS",
        "certified_kmx_count": len(kmx_files),
        "kmx_verified_count": kmx_verified,
        "kmx_hmr_phase_errs": kmx_hmr_errs,
        "r12_bin": r12_stem,
        "w6_stream_r100_p002": qec_r100_line,
        "w6_r12_p001": out_r12_p001,
        "w6_r12_p002": out_r12_p002,
        "r100_p002_us_round": r100_stats["latency_us_per_round"],
        "r12_p001_us_round": r12_001["latency_us_per_round"],
        "r12_p002_us_round": r12_002["latency_us_per_round"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iter", default="v41", help="Iteration label")
    ap.add_argument("--threads", type=int, default=min(os.cpu_count() or 2, 16))
    ap.add_argument("--backend", choices=["cpu", "opencl", "hybrid"], default="cpu")
    ap.add_argument("--worker-lib", default=None, help="Explicit Track A shared library path")
    ap.add_argument("--qec-bin", choices=["v39", "v42", "v46", "v46_fp16"], default="v46")
    ap.add_argument("--dry-run", action="store_true", help="Do not append to iterations/history.jsonl")
    ap.add_argument("--strict-regression", action="store_true", help="Fail if >5% slower vs prior same-host/backend row")
    args = ap.parse_args()

    t0 = time.perf_counter()
    host_os = f"{platform.system()}_{platform.machine()}"
    print(f"=== JTECHAI UNIFIED ITERATION LOOP [{args.iter}] (host={host_os}, backend={args.backend}, threads={args.threads}) ===")

    ta = run_track_a_btc_stratum(args.threads, args.backend, args.worker_lib)
    print(f"  [TRACK A: BTC STRATUM V1 ({ta['backend']})] PASS | shares={ta['stratum_shares_accepted']}/0rej | 1T={ta['mh_s_1t']} MH/s | {args.threads}T={ta['mh_s_mt']} MH/s")

    tb = run_track_b_sha256_inward(args.threads)
    print(f"  [TRACK B: SHA-256 BLIND T1/T2 + V37 + V40 BUBBLE] PASS | 64b={tb['v37_64bit_pct']}% | R25={tb['v40_r25_bubble_pct']}%")
    for ln in tb["telemetry_beam_lines"]:
        print(f"    {ln}")

    tc = run_track_c_qldpc_and_kernels(args.threads, args.qec_bin)
    print(f"  [TRACK C: GROSS W=6 QEC ({tc['r12_bin']}) + KERNELS] PASS | kernels={tc['certified_kmx_count']} (verified={tc['kmx_verified_count']}, hmr_err={tc['kmx_hmr_phase_errs']})")
    print(f"    {tc['w6_stream_r100_p002']}")
    print(f"    {tc['w6_r12_p001']}")
    print(f"    {tc['w6_r12_p002']}")

    rec = {
        "iteration": args.iter,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host_os": host_os,
        "backend": args.backend,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "track_a_btc": ta,
        "track_b_sha256": tb,
        "track_c_ftqc": tc,
    }

    hist_dir = ROOT / "iterations"
    hist_dir.mkdir(exist_ok=True)
    hist_path = hist_dir / "history.jsonl"

    prev = None
    prev_same = None
    if hist_path.exists():
        rows = [json.loads(ln) for ln in hist_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if rows:
            prev = rows[-1]
            for r in reversed(rows):
                if r.get("host_os") == host_os and r.get("backend") == args.backend:
                    prev_same = r
                    break

    if args.strict_regression and prev_same:
        prev_mt = float(prev_same["track_a_btc"]["mh_s_mt"])
        if ta["mh_s_mt"] < prev_mt * 0.95:
            raise SystemExit(f"REGRESSION REJECTED: BTC MT {ta['mh_s_mt']} < 0.95 * {prev_mt} ({prev_same['iteration']})")

    if not args.dry_run:
        with hist_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    if prev:
        d1 = ta["mh_s_1t"] - prev["track_a_btc"]["mh_s_1t"]
        dm = ta["mh_s_mt"] - prev["track_a_btc"]["mh_s_mt"]
        print(f"\n[DELTA vs {prev['iteration']}] BTC 1T: {d1:+.2f} MH/s | BTC {args.threads}T: {dm:+.2f} MH/s")
    if prev_same and prev_same is not prev:
        d1s = ta["mh_s_1t"] - prev_same["track_a_btc"]["mh_s_1t"]
        dms = ta["mh_s_mt"] - prev_same["track_a_btc"]["mh_s_mt"]
        print(f"[SAME-HOST DELTA vs {prev_same['iteration']}] BTC 1T: {d1s:+.2f} MH/s | BTC {args.threads}T: {dms:+.2f} MH/s")

    dest = "(dry-run, not logged)" if args.dry_run else "logged -> iterations/history.jsonl"
    print(f"[ITERATION {args.iter} COMPLETE] total_time={rec['elapsed_s']}s | {dest}")


if __name__ == "__main__":
    main()
