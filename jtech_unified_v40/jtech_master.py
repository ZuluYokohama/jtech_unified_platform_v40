#!/usr/bin/env python3
"""
JTechAI Unified Platform Master CLI (`jtech_master.py`) — v59 Apex Projection Convergence
-----------------------------------------------------------------------------------------
Cohesive master orchestrator unifying Track A (BTC/Stratum + Sheaf), Track B (ARX),
Track C (Gross [[144, 12, 12]] QEC + Zero-Copy uint8 Hexagon V73 NPU Bridge), and QCC Apex
(`dfthcsos` v59 Hypergraph F_2-Rank ANF + C11 DLL, `dqi/gf2` v59 F4-tower + Oryon/Adreno
XOR-triangle flip-graph, `invsqrt` v31 Zero-Mean Pade + v32 C11 64-lane search).

Subcommands: status | verify-kmx | gf2 | dfthc | invsqrt | qec-npu | qualify | handoff
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"
ITERS = ROOT / "iterations"


def _bin(stem: str) -> Path:
    for cand in (BUILD / f"{stem}.exe", BUILD / stem):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Missing binary in build/: {stem}")


def _run(cmd: list[str], cwd: Path = ROOT) -> subprocess.CompletedProcess[str]:
    print(f"[RUN] {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)
    if proc.stdout.strip():
        print(proc.stdout.strip())
    if proc.returncode != 0:
        if proc.stderr.strip():
            print(proc.stderr.strip(), file=sys.stderr)
        raise SystemExit(proc.returncode)
    return proc


def cmd_status(_: argparse.Namespace) -> int:
    ftqc_kmx = sorted((ROOT / "ftqc_stack" / "kernels").glob("*.kmx"))
    qcc_kmx = sorted((ROOT / "qcc_apex" / "kernels").glob("*.kmx"))
    dfthc_v60_kmx = sorted((ROOT / "qcc" / "dfthcsos").glob("*.kmx"))
    qcc_py = sorted((ROOT / "qcc_apex").glob("*.py"))
    hist_lines = [l for l in (ITERS / "history.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()] if (ITERS / "history.jsonl").exists() else []
    qnn_ok = False
    try:
        import onnxruntime as ort
        qnn_ok = (Path(ort.__file__).resolve().parent.parent / "onnxruntime_qnn" / "onnxruntime_providers_qnn.dll").exists()
    except Exception:
        pass
    bins = sorted(p.name for p in BUILD.glob("*")) if BUILD.exists() else []
    info = {
        "version": "v61_zenbook_push",
        "python": sys.executable,
        "machine": platform.machine(),
        "os": platform.system(),
        "ftqc_kernels": len(ftqc_kmx),
        "qcc_apex_kernels": len(qcc_kmx),
        "dfthcsos_v60_kernels": len(dfthc_v60_kmx),
        "total_certified_kmx": len(ftqc_kmx) + len(qcc_kmx) + len(dfthc_v60_kmx),
        "qcc_apex_py_modules": len(qcc_py),
        "qnn_htp_dll_present": qnn_ok,
        "history_jsonl_rows": len(hist_lines),
        "built_targets": len(bins),
    }
    print(json.dumps(info, indent=2))
    return 0


def cmd_verify_kmx(args: argparse.Namespace) -> int:
    kmx_v46 = _bin("kmx_verify_v46_bin")
    tri_hal = _bin("kmb_tri_hal_verify")
    _run([
        str(kmx_v46),
        str(ROOT / "ftqc_stack" / "kernels"),
        str(ROOT / "qcc_apex" / "kernels"),
        str(ROOT / "qcc" / "dfthcsos"),
        "--batches", "2",
        "--threads", str(args.threads),
        "--json", str(ITERS / "v61_kmx_50_audit.json"),
    ])
    qcc_cases = [
        ("qcc_apex/kernels/gf12_mul_42t_0t_uncomp_37q.kmx", 24, 12, 64),
        ("qcc_apex/kernels/gf12_mul_f4tower_r42_v59.kmx", 24, 12, 64),
        ("qcc_apex/kernels/gf8_mul_r24_v59.kmx", 16, 8, 64),
        ("qcc_apex/kernels/gf12_inv_66t_43q.kmx", 12, 12, 64),
        ("qcc_apex/kernels/angle_k_spectral_anf_v43.kmx", 12, 8, 128),
        ("qcc_apex/kernels/angle_k_spectral_anf_v59.kmx", 12, 8, 128),
        ("qcc_apex/kernels/angle_k_packed_w4_8b_v41.kmx", 12, 32, 128),
        ("qcc_apex/kernels/angle_k_packed_w5_7b_v57.kmx", 12, 35, 128),
        ("qcc_apex/kernels/invsqrt_v19_physical_certified.kmx", 22, 0, 128),
        ("qcc_apex/kernels/invsqrt_v27_ad6_c24_champ.kmx", 22, 0, 128),
        ("qcc_apex/kernels/invsqrt_v31_champ.kmx", 22, 0, 128),
        ("qcc_apex/kernels/invsqrt_v33_champ.kmx", 22, 0, 128),
        ("qcc_apex/kernels/invsqrt_v42_merged_q85_champ.kmx", 22, 0, 128),
        ("qcc/dfthcsos/angle_k_v60_packed_A2364_w25_7b_lam2.kmx", 12, 175, 384),
        ("qcc/dfthcsos/angle_k_v60_packed_A2364_w25_6b_lam2.kmx", 12, 150, 384),
        ("qcc/dfthcsos/angle_k_v60_packed_A1596_w25_6b_lam2.kmx", 11, 150, 384),
        ("qcc/dfthcsos/angle_k_v60_packed_A800_w25_6b_lam2.kmx", 10, 150, 384),
    ]
    for rel, ni, no, qc in qcc_cases:
        _run([str(tri_hal), str(ROOT / rel), str(ni), str(no), str(qc)])
    return 0


def cmd_gf2(_: argparse.Namespace) -> int:
    _run([sys.executable, str(ROOT / "methods_wcnf" / "verify_gf2_8_rank.py"), "--json", str(ITERS / "v59_gf2_8_best.json")])
    _run([sys.executable, str(ROOT / "qcc_apex" / "dqi_gf12_66t_hmr_inv.py")])
    _run([sys.executable, str(ROOT / "qcc_apex" / "dqi_gf12_66t_schur_v51.py")])
    return 0


def cmd_dfthc(_: argparse.Namespace) -> int:
    _run([str(_bin("dfthc_anf_accel_v59")), "--selftest"])
    _run([sys.executable, str(ROOT / "qcc_apex" / "dfthc_accel_ctypes.py")])
    _run([sys.executable, str(ROOT / "qcc_apex" / "dfthcsos_spectral_anf_v59.py")])
    _run([sys.executable, str(ROOT / "qcc_apex" / "dfthcsos_15loader_hybrid_v57.py"), "--self-test"])
    _run([sys.executable, str(ROOT / "qcc_apex" / "train_dfthc_kink_anf_rtx5070.py"), "--self-test"])
    return 0


def cmd_invsqrt(_: argparse.Namespace) -> int:
    tri_hal = _bin("kmb_tri_hal_verify")
    _run([sys.executable, str(ROOT / "qcc_apex" / "compile_invsqrt_v29_isqrt_proto.py")])
    _run([sys.executable, str(ROOT / "qcc_apex" / "compile_invsqrt_v31_zeromean_pade.py")])
    _run([sys.executable, str(ROOT / "qcc_apex" / "compile_invsqrt_v32_sliced_search.py")])
    _run([sys.executable, str(ROOT / "qcc_apex" / "compile_invsqrt_v33_joint_pade.py")])
    _run([sys.executable, str(ROOT / "qcc_apex" / "compile_invsqrt_v34_q44_isqrt.py")])
    _run([str(tri_hal), str(ROOT / "qcc_apex" / "kernels" / "invsqrt_v27_ad6_c24_champ.kmx"), "22", "0", "128"])
    _run([str(tri_hal), str(ROOT / "qcc_apex" / "kernels" / "invsqrt_v31_champ.kmx"), "22", "0", "128"])
    _run([str(tri_hal), str(ROOT / "qcc_apex" / "kernels" / "invsqrt_v33_champ.kmx"), "22", "0", "128"])
    _run([str(tri_hal), str(ROOT / "qcc_apex" / "artifacts" / "invsqrt_v34_q44_isqrt.kmx"), "22", "0", "128"])
    return 0


def cmd_qec_npu(_: argparse.Namespace) -> int:
    _run([sys.executable, str(ROOT / "qec_realtime" / "gross_w6_npu_bridge_v60.py")])
    return 0


def seal_master_ledger() -> Path:
    sys.path.insert(0, str(ROOT / "btc_stratum"))
    from sheaf_verify import Ledger

    ledger = Ledger()
    for name in (
        "v61_kmx_50_audit.json",
        "v61_invsqrt_v42_report.json",
        "v61_invsqrt_v43_report.json",
        "v61_dfthcsos_v60_report.json",
        "v59_gf2_8_best.json",
        "v59_gf2_12_best.json",
        "v59_dfthc_accel_report.json",
        "v60_npu_qec_bridge.json",
        "v61_zenbook_push_vv.json",
    ):
        p = ITERS / name
        if p.exists():
            raw = p.read_bytes()
            ledger.append_event(
                "v61_artifact_receipt",
                {
                    "file": f"iterations/{name}",
                    "bytes": len(raw),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                },
            )
    ok, n_ev, err = ledger.verify_chain()
    assert ok, f"Ledger chain failed: {err}"
    out_ledger = ITERS / "v61_master_ledger.jsonl"
    ledger.export_jsonl(out_ledger)
    _run([sys.executable, str(ROOT / "btc_stratum" / "sheaf_verify.py"), "--verify", str(out_ledger)])
    return out_ledger


def cmd_qualify(args: argparse.Namespace) -> int:
    if platform.system() == "Windows":
        _run([
            "powershell", "-ExecutionPolicy", "Bypass", "-File",
            str(ROOT / "qualify_zenbook.ps1"),
            "-IterTag", args.iter,
            "-Backend", args.backend,
            "-QecBin", args.qec_bin,
            "-Threads", str(args.threads),
        ])
    else:
        _run([
            sys.executable, str(ROOT / "run_iteration_loop.py"),
            "--iter", args.iter,
            "--backend", args.backend,
            "--qec-bin", args.qec_bin,
            "--threads", str(args.threads),
        ])
    seal_master_ledger()
    return 0


def build_handoff_manifest() -> Path:
    ITERS.mkdir(parents=True, exist_ok=True)
    receipts: dict[str, dict] = {}
    for key, fname in (
        ("kmx_50_audit", "v61_kmx_50_audit.json"),
        ("invsqrt_v42", "v61_invsqrt_v42_report.json"),
        ("invsqrt_v43_q48", "v61_invsqrt_v43_report.json"),
        ("dfthcsos_v60", "v61_dfthcsos_v60_report.json"),
        ("gf2_8_best", "v59_gf2_8_best.json"),
        ("gf2_12_best", "v59_gf2_12_best.json"),
        ("dfthc_accel", "v59_dfthc_accel_report.json"),
        ("npu_qec_bridge_v60", "v60_npu_qec_bridge.json"),
        ("zenbook_qualify_vv", "v61_zenbook_push_vv.json"),
    ):
        p = ITERS / fname
        if p.exists():
            receipts[key] = json.loads(p.read_text(encoding="utf-8-sig"))

    last_history = None
    hp = ITERS / "history.jsonl"
    if hp.exists():
        lines = [l for l in hp.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
        if lines:
            last_history = json.loads(lines[-1])

    manifest_paths: list[Path] = []
    manifest_paths.extend(sorted((ROOT / "qcc_apex").glob("*.py")))
    manifest_paths.extend(sorted((ROOT / "qcc_apex" / "kernels").glob("*.kmx")))
    manifest_paths.extend(sorted((ROOT / "qcc" / "invsqrt_v39").glob("*.py")))
    manifest_paths.extend(sorted((ROOT / "qcc" / "invsqrt_v39").glob("*.kmx")))
    manifest_paths.extend(sorted((ROOT / "qcc" / "dfthcsos").glob("*.py")))
    manifest_paths.extend(sorted((ROOT / "qcc" / "dfthcsos").glob("*.kmx")))
    manifest_paths.extend(sorted((ROOT / "ftqc_stack" / "kernels").glob("*.kmx")))
    for rel in (
        "jtech_master.py",
        "run_iteration_loop.py",
        "qualify_zenbook.ps1",
        "build_win_arm64.ps1",
        "build_all.sh",
        "ftqc_stack/kmx_verify_v46.c",
        "ftqc_stack/kmb_tri_hal_verify.c",
        "qcc_apex/dfthc_anf_accel_v59.c",
        "qcc_apex/kickmix_fast_eval_v59.c",
        "methods_wcnf/gf2_flip_graph_v59.c",
        "methods_wcnf/gf2_flip_graph_opencl_v59.c",
        "methods_wcnf/seed_gf2_schemes_v59.py",
        "qec_realtime/gross_w6_tri_v46.c",
        "qec_realtime/gross_w6_npu_bridge_v59.py",
        "qec_realtime/gross_w6_npu_bridge_v60.py",
        "methods_arx/verify_arx_fips.py",
    ):
        p = ROOT / rel
        if p.exists():
            manifest_paths.append(p)
    for p in sorted(list(ITERS.glob("v60_*.json*")) + list(ITERS.glob("v61_*.json*"))):
        if p.name not in ("handoff_v59.json", "handoff_v60.json", "handoff_v61.json"):
            manifest_paths.append(p)

    seen = set()
    sha_manifest = []
    for p in manifest_paths:
        rp = p.resolve()
        if rp in seen:
            continue
        seen.add(rp)
        raw = rp.read_bytes()
        sha_manifest.append({
            "path": rp.relative_to(ROOT).as_posix(),
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        })

    handoff = {
        "schema": "grokbot.handoff.v1",
        "version": "v61_zenbook_push",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source_host": "Zenbook A14 UX3407QA (Snapdragon X Plus X1P-42-100, Windows 11 ARM64 + WSL2)",
        "target_host": "WBeast (RTX 5070 sm_120)",
        "gpu_env_lock": {
            "CUDA_VISIBLE_DEVICES": "0",
            "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.80",
            "single_gpu_psu_guard": True,
        },
        "anf_selection_guard": {
            "rule": "strict_zero_truncation_error_only",
            "max_abs_trunc_err_allowed": 0,
        },
        "ready_commands": {
            "wbeast_train_dfthc": (
                "CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.80 "
                "python3 qcc_apex/train_dfthc_kink_anf_rtx5070.py "
                "--data-dir $FEMOCO_DATA_DIR "
                "--target-brot 7 --target-r 52 --target-b 44 --target-c 44 "
                "--steps 6000 --lr 2e-3 --word-descent --out-npz qcc_apex/artifacts/dfthcsos_kink_b7_r52.npz"
            ),
            "wbeast_compile_loaders_v60": (
                "python3 qcc_apex/dfthcsos_15loader_hybrid_v57.py "
                "--npz qcc_apex/artifacts/dfthcsos_kink_b7_r52.npz --brot 7 --w-pack 25 --swap-bits 1 "
                "--loader-mode v60_nounswap --q-cap 384 --out-dir qcc_apex/artifacts/dfthcsos_loaders_v60"
            ),
            "wbeast_score_v60": (
                "python3 qcc_apex/train_dfthc_kink_anf_rtx5070.py "
                "--score-npz qcc_apex/artifacts/dfthcsos_kink_b7_r52.npz --brot 7"
            ),
            "zenbook_verify_all": "powershell -ExecutionPolicy Bypass -File qualify_zenbook.ps1 -IterTag v61_zenbook_push -Backend hybrid -QecBin v46",
            "master_cli_verify_kmx": "python jtech_master.py verify-kmx",
        },
        "verified_metrics": {
            "history_latest": last_history,
            **receipts,
        },
        "sha256_manifest": sha_manifest,
    }
    out_p = ITERS / "handoff_v61.json"
    out_p.write_text(json.dumps(handoff, indent=2), encoding="utf-8")
    print(f"[HANDOFF] Wrote {out_p} ({len(sha_manifest)} files hashed)")
    return out_p


def cmd_handoff(_: argparse.Namespace) -> int:
    seal_master_ledger()
    build_handoff_manifest()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="JTechAI Unified Platform Master CLI (v61)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Inspect silicon backends, kernels, and built targets")

    p_kmx = sub.add_parser("verify-kmx", help="Run kmx_verify_v46_bin (50 kernels) + kmb_tri_hal_verify (17 QCC kernels)")
    p_kmx.add_argument("--threads", type=int, default=8)

    sub.add_parser("gf2", help="Run GF(2^k) scheme verification & DQI GF(2^12) checks")
    sub.add_parser("dfthc", help="Run C11 OpenMP ANF accelerator selftest, ctypes bench & DFTHCSOS v60")
    sub.add_parser("invsqrt", help="Run v29/v31/v32/v33/v34 & Tri-HAL certify v27/v31/v33/v34/v42")
    sub.add_parser("qec-npu", help="Run NEON sparse-skip & gated Hexagon V73 NPU -> gross_w6_tri_v46 bridge (v60)")

    p_q = sub.add_parser("qualify", help="Run full qualification & seal v61_master_ledger.jsonl")
    p_q.add_argument("--iter", default="v61_zenbook_push")
    p_q.add_argument("--backend", default="hybrid")
    p_q.add_argument("--qec-bin", default="v46")
    p_q.add_argument("--threads", type=int, default=8)

    sub.add_parser("handoff", help="Seal ledger & emit Grokbot-compatible iterations/handoff_v61.json")

    args = ap.parse_args()
    dispatch = {
        "status": cmd_status,
        "verify-kmx": cmd_verify_kmx,
        "gf2": cmd_gf2,
        "dfthc": cmd_dfthc,
        "invsqrt": cmd_invsqrt,
        "qec-npu": cmd_qec_npu,
        "qualify": cmd_qualify,
        "handoff": cmd_handoff,
    }
    return dispatch[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
