#!/usr/bin/env python3
"""
Step 2 Benchmark & Threshold Driver (`run_qec_threshold_v46.py`):
  1. 3-trial median steady-thermal comparison of v39, v42 (FP32/FP16), and v46 (FP32/FP16) on R=12 (24,576 rounds)
     plus v29 vs v46 (FP32/FP16) on R=100 (25,600 rounds, p=0.002).
  2. High-statistics R=100 proof: 128 batches = 2,048 streams = 204,800 rounds at p=0.001 & p=0.002.
  3. Full R=12 threshold sweep across p = 0.001..0.009 comparing OSD-0 vs OSD-CS(24).
  4. Soft-prior warm-start ablation (--prior-beta in 0.0, 0.25, 0.5, 1.0, 1.5) at p=0.002, 0.004, 0.006.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"

LINE_RE = re.compile(
    r"syn_viol=(\d+)\s+t1_16way=(\d+)\s+t2_relay=(\d+)\s+t3_osd=(\d+)\s+"
    r"log_err=(\d+)\s+\(pL_cyc=([0-9.eE+-]+)\)\s+latency=([0-9.]+)us/round"
)


def _exe(stem: str) -> Path:
    for c in (BUILD / f"{stem}.exe", BUILD / stem):
        if c.exists():
            return c
    raise FileNotFoundError(f"Missing binary for {stem}")


def run_qec(stem: str, args: list[str]) -> dict:
    p = _exe(stem)
    pr = subprocess.run([str(p), *args], capture_output=True, text=True, check=True)
    line = pr.stdout.strip().splitlines()[-1]
    m = LINE_RE.search(line)
    assert m, f"Could not parse QEC output: {line}"
    d = {
        "raw": line,
        "syn_viol": int(m.group(1)),
        "t1_16way": int(m.group(2)),
        "t2_relay": int(m.group(3)),
        "t3_osd": int(m.group(4)),
        "log_err": int(m.group(5)),
        "pL_cyc": float(m.group(6)),
        "us_per_round": float(m.group(7)),
    }
    assert d["syn_viol"] == 0, f"CRITICAL syn_viol != 0: {line}"
    return d


def median_run(stem: str, args: list[str], trials: int = 3) -> dict:
    runs = [run_qec(stem, args) for _ in range(trials)]
    lats = [r["us_per_round"] for r in runs]
    med_lat = statistics.median(lats)
    # pick run closest to median
    best = min(runs, key=lambda r: abs(r["us_per_round"] - med_lat))
    best = dict(best)
    best["trials_us"] = lats
    best["median_us"] = round(med_lat, 3)
    return best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--json", type=Path, default=ROOT / "iterations" / "v46_qec_threshold.json")
    args = ap.parse_args()

    t = str(args.threads)
    report: dict = {"threads": args.threads, "trials": args.trials}

    print(f"=== [1] Steady {args.trials}-Trial Median R=12 Comparison (24,576 rounds/p, threads={t}) ===")
    r12_cmp: dict[str, dict] = {}
    for stem in [
        "gross_w6_r12_memory_v39_bin",
        "gross_w6_hybrid_v42_bin",
        "gross_w6_hybrid_v42_fp16_bin",
        "gross_w6_tri_v46_bin",
        "gross_w6_tri_v46_fp16_bin",
    ]:
        r12_cmp[stem] = {}
        for p in ("0.001", "0.002", "0.003"):
            d = median_run(stem, [p, "128", t], trials=args.trials)
            assert d["log_err"] == 0, f"Unexpected log_err at p={p} on {stem}: {d['raw']}"
            r12_cmp[stem][p] = d
            print(f"  {stem:30s} p={p} | med={d['median_us']:6.3f}us/rnd (trials={d['trials_us']}) | t3={d['t3_osd']} syn=0 log=0")
    report["r12_comparison"] = r12_cmp

    print(f"\n=== [2] R=100 Continuous Stream Comparison (p=0.002, 25,600 rounds) ===")
    r100_cmp = {
        "gross_w6_infinite_stream_v29_bin": median_run("gross_w6_infinite_stream_v29_bin", ["0.002", "16", t], trials=args.trials),
        "gross_w6_tri_v46_bin": median_run("gross_w6_tri_v46_bin", ["0.002", "16", t, "100"], trials=args.trials),
        "gross_w6_tri_v46_fp16_bin": median_run("gross_w6_tri_v46_fp16_bin", ["0.002", "16", t, "100"], trials=args.trials),
    }
    for k, d in r100_cmp.items():
        assert d["log_err"] == 0
        print(f"  {k:34s} | med={d['median_us']:6.3f}us/rnd (trials={d['trials_us']}) | t3={d['t3_osd']} syn=0 log=0")
    report["r100_comparison"] = r100_cmp

    # Pick faster v46 binary for high-stats R=100 proof
    best_r100_stem = min(
        ("gross_w6_tri_v46_bin", "gross_w6_tri_v46_fp16_bin"),
        key=lambda s: r100_cmp[s]["median_us"],
    )
    print(f"\n=== [3] High-Statistics R=100 Proof ({best_r100_stem}, 128 batches = 204,800 rounds/p) ===")
    r100_204k = {}
    for p in ("0.001", "0.002"):
        d = run_qec(best_r100_stem, [p, "128", t, "100", "--allow-log-err"])
        r100_204k[p] = d
        print(f"  p={p} | 204,800 rnds | syn={d['syn_viol']} log_err={d['log_err']} (pL_cyc={d['pL_cyc']:.3e}) | t3={d['t3_osd']} | {d['us_per_round']:.3f}us/rnd")
    report["r100_204k_proof"] = {"kernel": best_r100_stem, "results": r100_204k}

    print(f"\n=== [4] Full R=12 Threshold Sweep (p=0.001..0.009, 24,576 rounds/p | OSD-0 vs OSD-CS(24)) ===")
    thresh_curve = []
    for i in range(1, 10):
        p = f"0.00{i}"
        d0 = run_qec("gross_w6_tri_v46_fp16_bin", [p, "128", t, "12", "--osd-cs", "0", "--allow-log-err"])
        dcs = run_qec("gross_w6_tri_v46_fp16_bin", [p, "128", t, "12", "--osd-cs", "24", "--allow-log-err"])
        thresh_curve.append({"p": float(p), "osd0": d0, "osd_cs24": dcs})
        print(
            f"  p={p} | OSD-0: log={d0['log_err']:4d} ({d0['pL_cyc']:.2e}) {d0['us_per_round']:6.2f}us | "
            f"OSD-CS(24): log={dcs['log_err']:4d} ({dcs['pL_cyc']:.2e}) {dcs['us_per_round']:6.2f}us | syn=0"
        )
    report["threshold_curve_r12"] = thresh_curve

    print(f"\n=== [5] Soft-Prior Warm-Start Ablation (s @ H^T beta in 0.0..1.5, 64 batches = 12,288 rnds/p) ===")
    ablation = []
    for p in ("0.002", "0.004", "0.006"):
        row = {"p": float(p), "betas": {}}
        for beta in ("0.0", "0.25", "0.5", "1.0", "1.5"):
            d = run_qec("gross_w6_tri_v46_fp16_bin", [p, "64", t, "12", "--prior-beta", beta, "--allow-log-err"])
            row["betas"][beta] = d
            print(f"  p={p} beta={beta:4s} | t1={d['t1_16way']:5d} t2={d['t2_relay']:4d} t3={d['t3_osd']:4d} log={d['log_err']:3d} | {d['us_per_round']:6.2f}us/rnd")
        ablation.append(row)
    report["soft_prior_ablation"] = ablation

    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
