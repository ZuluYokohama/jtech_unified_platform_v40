"""
build_kaggle_submission.py — Official Kaggle 161954 Packager & Preflight Validator
--------------------------------------------------------------------------------
Implements every structural and numerical check from `google-quantum-ai-metric.ipynb`:
  - ALLOWED_INSTRUCTIONS & MAX_QUBIT_OR_BIT_ID (2**30 // 1536 = 699,050)
  - Strict Benchmark I (`invsqrt.kmx`): single `"x"` register (22 qubits) + C11/OpenMP
    exhaustive 4,194,303-input proof via `build/invsqrt_exhaustive_verify_bin.exe`
  - Benchmark II (`dqi.kmx`): register count/name & allowed instruction validation
  - Benchmark III (`dfthcsos/`): `angle_k_0..angle_k_<n-1>` stem uniqueness,
    QUBIT_CAP check, and strict `submission.npz` schema (`NPZ_SPEC`, `MAX_NPZ_BYTES = 2**26`,
    `.npy` v1.0 headers, little-endian plain numeric dtypes, `ORBITALS = 76`)
  - `export_clean_dfthcsos_npz()`: strips debug/metadata keys and emits spec-clean `.npz`
  - `lower_inline_if_to_push_pop()`: converts inline `if b<idx>` to `PUSH_CONDITION`/`POP_CONDITION`
  - `--run-official-metric`: delegates to official `kickmix`/`verifiers`/`metric` if installed
  - `--self-test`: builds and validates a synthetic + Benchmark-I real submission zip
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import stat
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]

ALLOWED_INSTRUCTIONS = {
    "X",
    "CX",
    "CCX",
    "Z",
    "CZ",
    "CCZ",
    "Z_POW",
    "NEG",
    "SWAP",
    "CSWAP",
    "R",
    "HMR",
    "BIT_INVERT",
    "BIT_STORE0",
    "BIT_STORE1",
    "PUSH_CONDITION",
    "POP_CONDITION",
    "INFO_TAG",
    "DEBUG_PRINT",
}

MAX_QUBIT_OR_BIT_ID = (2**30) // 1536  # 699,050
MAX_NPZ_BYTES = 2**26  # 67,108,864
ORBITALS = 76
DFTHC_DEFAULT_QUBIT_CAP = 128

NPZ_SPEC: dict[str, tuple[str, tuple[Any, ...]]] = {
    "U": ("f", ("R", "B", ORBITALS)),
    "W": ("f", ("R", "B", "C")),
    "H2_I": ("f", ("R", "C")),
    "H1_I": ("f", ()),
    "Hsym_lower": ("f", (ORBITALS * (ORBITALS + 1) // 2,)),
    "tree_edges": ("iu", (ORBITALS - 1, 2)),
}

_Q_RE = re.compile(r"^q(\d+)$", re.IGNORECASE)
_B_RE = re.compile(r"^b(\d+)$", re.IGNORECASE)
_R_RE = re.compile(r"^r(\d+)$", re.IGNORECASE)


def find_verifier_bin(stem: str) -> Path | None:
    for cand in (REPO_ROOT / "build" / f"{stem}.exe", REPO_ROOT / "build" / stem):
        if cand.is_file():
            return cand
    return None


def find_exhaustive_verifier_bin() -> Path | None:
    return find_verifier_bin("invsqrt_exhaustive_verify_bin")


def lower_inline_if_to_push_pop(src_text: str) -> tuple[str, int]:
    """Rewrite inline `OP ... if bK` into grouped `PUSH_CONDITION bK ... POP_CONDITION`."""
    out_lines: list[str] = []
    active_cb: str | None = None
    converted = 0

    for raw in src_text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            out_lines.append(raw)
            continue
        parts = line.split()
        if len(parts) >= 3 and parts[-2] == "if" and _B_RE.match(parts[-1]):
            cb = parts[-1]
            core = " ".join(parts[:-2])
            if active_cb != cb:
                if active_cb is not None:
                    out_lines.append("POP_CONDITION")
                out_lines.append(f"PUSH_CONDITION {cb}")
                active_cb = cb
            out_lines.append(core)
            converted += 1
        else:
            if active_cb is not None:
                out_lines.append("POP_CONDITION")
                active_cb = None
            out_lines.append(raw)

    if active_cb is not None:
        out_lines.append("POP_CONDITION")
    return "\n".join(out_lines) + "\n", converted


def validate_kmx_file(
    kmx_path: Path,
    *,
    max_registers: int | None = None,
    required_reg0_name: str | None = None,
    required_reg0_len: int | None = None,
    qubit_cap: int | None = None,
    require_no_inline_if: bool = False,
) -> dict[str, Any]:
    if not kmx_path.is_file():
        raise FileNotFoundError(f"Missing kmx file: {kmx_path}")

    registers: dict[int, dict[str, Any]] = {}
    max_q = -1
    max_b = -1
    n_ops = 0
    toffolis = 0
    n_hmr = 0
    n_zpow = 0
    n_inline_if = 0
    n_push_pop = 0
    unknown_ops: list[str] = []
    cond_depth = 0
    cond_underflow = 0

    with kmx_path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("REGISTER "):
                # e.g. REGISTER r0 "x"
                m = re.match(r'^REGISTER\s+(r\d+)\s+"([^"]*)"\s*$', line)
                if not m:
                    raise ValueError(f"{kmx_path}:{line_no}: malformed REGISTER line: {line}")
                r_idx = int(m.group(1)[1:])
                registers[r_idx] = {"name": m.group(2), "qubits": [], "bits": []}
                continue
            if line.startswith("APPEND_TO_REGISTER "):
                parts = line.split()
                if len(parts) != 3 or not _R_RE.match(parts[2]):
                    raise ValueError(f"{kmx_path}:{line_no}: malformed APPEND_TO_REGISTER: {line}")
                r_idx = int(parts[2][1:])
                if r_idx not in registers:
                    raise ValueError(f"{kmx_path}:{line_no}: unknown register r{r_idx}")
                if _Q_RE.match(parts[1]):
                    q_id = int(parts[1][1:])
                    max_q = max(max_q, q_id)
                    registers[r_idx]["qubits"].append(q_id)
                elif _B_RE.match(parts[1]):
                    b_id = int(parts[1][1:])
                    max_b = max(max_b, b_id)
                    registers[r_idx]["bits"].append(b_id)
                else:
                    raise ValueError(f"{kmx_path}:{line_no}: malformed APPEND_TO_REGISTER target: {line}")
                continue

            parts = line.split()
            if len(parts) >= 3 and parts[-2] == "if" and _B_RE.match(parts[-1]):
                cb = int(parts[-1][1:])
                max_b = max(max_b, cb)
                n_inline_if += 1
                parts = parts[:-2]

            op = parts[0]
            if op not in ALLOWED_INSTRUCTIONS:
                unknown_ops.append(f"L{line_no}:{op}")
                continue

            n_ops += 1
            if op in ("CCX", "CCZ", "CSWAP"):
                toffolis += 1
            elif op == "HMR":
                n_hmr += 1
            elif op == "Z_POW":
                n_zpow += 1
            elif op == "PUSH_CONDITION":
                n_push_pop += 1
                cond_depth += 1
            elif op == "POP_CONDITION":
                n_push_pop += 1
                if cond_depth == 0:
                    cond_underflow += 1
                else:
                    cond_depth -= 1

            for tok in parts[1:]:
                mq = _Q_RE.match(tok)
                if mq:
                    max_q = max(max_q, int(mq.group(1)))
                mb = _B_RE.match(tok)
                if mb:
                    max_b = max(max_b, int(mb.group(1)))

    num_qubits = max_q + 1 if max_q >= 0 else 0
    num_cbits = max_b + 1 if max_b >= 0 else 0
    largest_id = max(max_q, max_b)

    errors: list[str] = []
    warnings: list[str] = []

    if unknown_ops:
        errors.append(f"disallowed instructions: {unknown_ops[:5]}")
    if largest_id >= MAX_QUBIT_OR_BIT_ID:
        errors.append(f"largest_id={largest_id} >= MAX_QUBIT_OR_BIT_ID={MAX_QUBIT_OR_BIT_ID}")
    if cond_depth != 0 or cond_underflow != 0:
        errors.append(f"unbalanced PUSH/POP condition stack (depth={cond_depth}, underflow={cond_underflow})")
    if max_registers is not None and len(registers) > max_registers:
        errors.append(f"num_registers={len(registers)} > max_registers={max_registers}")
    if required_reg0_name is not None:
        if 0 not in registers or registers[0]["name"] != required_reg0_name:
            errors.append(f"register r0 missing or name != {required_reg0_name!r}")
        elif required_reg0_len is not None and len(registers[0]["qubits"]) != required_reg0_len:
            errors.append(f"register r0 len={len(registers[0]['qubits'])} != {required_reg0_len}")
    if qubit_cap is not None and num_qubits > qubit_cap:
        errors.append(f"num_qubits={num_qubits} > qubit_cap={qubit_cap}")
    if n_inline_if > 0:
        msg = (
            f"circuit uses {n_inline_if} inline `if bK` clauses; verify official `kickmix` parser "
            "or convert with `--lower-push-condition` to `PUSH_CONDITION`/`POP_CONDITION`"
        )
        if require_no_inline_if:
            errors.append(msg)
        else:
            warnings.append(msg)

    return {
        "file": str(kmx_path),
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "num_qubits": num_qubits,
        "num_cbits": num_cbits,
        "largest_id": largest_id,
        "num_registers": len(registers),
        "registers": (
            {str(k): {"name": v["name"], "len": len(v["qubits"]) or len(v["bits"])} for k, v in registers.items()}
            if len(registers) <= 32
            else {"count": len(registers), "first_4": [v["name"] for _, v in list(registers.items())[:4]]}
        ),
        "n_ops": n_ops,
        "toffolis": toffolis,
        "n_hmr": n_hmr,
        "n_zpow": n_zpow,
        "n_inline_if": n_inline_if,
        "n_push_pop": n_push_pop,
    }


def read_npz_strict(npz_path: Path) -> dict[str, Any]:
    """Validate `submission.npz` against `google-quantum-ai-metric.ipynb::read_npz`."""
    if not npz_path.is_file():
        raise FileNotFoundError(f"Missing npz: {npz_path}")

    errors: list[str] = []
    array_info: dict[str, Any] = {}
    dims: dict[str, int] = {}
    total_bytes = 0
    arrays: dict[str, np.ndarray] = {}

    with zipfile.ZipFile(npz_path, "r") as zf:
        infos = zf.infolist()
        names = [i.filename for i in infos]
        non_npy = [n for n in names if not n.endswith(".npy")]
        if non_npy:
            errors.append(f"non-.npy entries present: {non_npy}")
        keys = {n[:-4] for n in names if n.endswith(".npy")}
        missing = sorted(set(NPZ_SPEC) - keys)
        extra = sorted(keys - set(NPZ_SPEC))
        if missing:
            errors.append(f"missing required arrays: {missing}")
        if extra:
            errors.append(f"unexpected extra arrays (strict read_npz fails on extras): {extra}")

        for info in infos:
            if not info.filename.endswith(".npy"):
                continue
            key = info.filename[:-4]
            if key not in NPZ_SPEC:
                continue
            kind_str, expected_shape = NPZ_SPEC[key]
            with zf.open(info, "r") as fh:
                raw = fh.read()
            bio = io.BytesIO(raw)
            try:
                version = np.lib.format.read_magic(bio)
                if version != (1, 0):
                    errors.append(f"{key}: .npy version={version}, expected (1, 0)")
                    continue
                shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(bio)
            except Exception as exc:
                errors.append(f"{key}: header parse failure: {exc}")
                continue

            nbytes = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
            total_bytes += nbytes
            if dtype.kind not in kind_str:
                errors.append(f"{key}: dtype kind={dtype.kind!r} not in {kind_str!r}")
            if dtype.hasobject or dtype.names is not None or dtype.subdtype is not None:
                errors.append(f"{key}: disallowed object/structured/subdtype dtype={dtype}")
            if dtype.byteorder == ">":
                errors.append(f"{key}: big-endian dtype={dtype} disallowed")
            if len(shape) != len(expected_shape):
                errors.append(f"{key}: rank {len(shape)} != expected {len(expected_shape)} ({expected_shape})")
            else:
                for got_d, exp_d in zip(shape, expected_shape):
                    if isinstance(exp_d, int):
                        if got_d != exp_d:
                            errors.append(f"{key}: shape {shape} dim {got_d} != {exp_d}")
                    else:
                        if exp_d in dims and dims[exp_d] != got_d:
                            errors.append(f"{key}: dimension {exp_d}={got_d} conflicts with prior {dims[exp_d]}")
                        dims[exp_d] = got_d
            array_info[key] = {"shape": list(shape), "dtype": str(dtype), "nbytes": nbytes, "fortran": bool(fortran_order)}

    if total_bytes > MAX_NPZ_BYTES:
        errors.append(f"total uncompressed array bytes {total_bytes} > MAX_NPZ_BYTES={MAX_NPZ_BYTES}")

    if not errors:
        with np.load(npz_path, allow_pickle=False) as data:
            for k in NPZ_SPEC:
                arr = data[k]
                arrays[k] = arr
                if arr.dtype.kind == "f" and not np.all(np.isfinite(arr)):
                    errors.append(f"{k}: contains non-finite values")
        edges = arrays.get("tree_edges")
        if edges is not None:
            if np.any(edges < 0) or np.any(edges >= ORBITALS):
                errors.append("tree_edges out of [0, 76) range")
            else:
                # Check spanning tree on ORBITALS vertices
                parent = list(range(ORBITALS))

                def find(a: int) -> int:
                    while parent[a] != a:
                        parent[a] = parent[parent[a]]
                        a = parent[a]
                    return a

                cycles = 0
                for u, v in edges:
                    ru, rv = find(int(u)), find(int(v))
                    if ru == rv:
                        cycles += 1
                    else:
                        parent[ru] = rv
                roots = len({find(i) for i in range(ORBITALS)})
                if cycles != 0 or roots != 1:
                    errors.append(f"tree_edges invalid spanning tree: cycles={cycles} components={roots}")

    return {
        "file": str(npz_path),
        "valid": len(errors) == 0,
        "errors": errors,
        "dims": dims,
        "total_bytes": total_bytes,
        "max_bytes": MAX_NPZ_BYTES,
        "arrays": array_info,
    }


def export_clean_dfthcsos_npz(src_npz: Path, out_npz: Path) -> dict[str, Any]:
    """Copy a workspace DFTHC `.npz` into strict Kaggle `submission.npz` schema."""
    with np.load(src_npz, allow_pickle=False) as src:
        missing = sorted(set(NPZ_SPEC) - set(src.files))
        if missing:
            raise ValueError(f"{src_npz} missing required keys: {missing}")
        payload: dict[str, np.ndarray] = {}
        for key, (kind_str, _) in NPZ_SPEC.items():
            arr = np.asarray(src[key])
            dt = (np.float32 if arr.dtype == np.float32 else np.float64) if kind_str == "f" else np.int32
            if arr.ndim == 0:
                arr = np.array(arr.item(), dtype=np.dtype(dt).newbyteorder("<"))
            else:
                arr = np.ascontiguousarray(arr, dtype=np.dtype(dt).newbyteorder("<"))
            payload[key] = arr

    # Downcast float64 -> float32 if uncompressed total exceeds MAX_NPZ_BYTES
    total = sum(a.nbytes for a in payload.values())
    if total > MAX_NPZ_BYTES:
        dt32 = np.dtype(np.float32).newbyteorder("<")
        for k in ("U", "W", "H2_I", "H1_I", "Hsym_lower"):
            if payload[k].ndim == 0:
                payload[k] = np.array(payload[k].item(), dtype=dt32)
            else:
                payload[k] = np.ascontiguousarray(payload[k], dtype=dt32)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_npz, **payload)
    return read_npz_strict(out_npz)


def run_exhaustive_invsqrt(kmx_path: Path, json_out: Path | None = None, threads: int = 8) -> dict[str, Any]:
    exe = find_exhaustive_verifier_bin()
    if exe is None:
        raise FileNotFoundError("invsqrt_exhaustive_verify_bin not found in build/; run build_win_arm64.ps1 first")
    cmd = [str(exe), str(kmx_path), "--threads", str(threads)]
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        cmd += ["--json", str(json_out)]
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
    report: dict[str, Any] = {
        "exit_code": proc.returncode,
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip(),
    }
    if json_out is not None and json_out.is_file():
        report["metrics"] = json.loads(json_out.read_text(encoding="utf-8"))
    return report


def run_dqi_verify(kmx_path: Path, json_out: Path | None = None, shots: int = 2048, threads: int = 8) -> dict[str, Any]:
    exe = find_verifier_bin("dqi_mbuc_verify_bin")
    if exe is None:
        raise FileNotFoundError("dqi_mbuc_verify_bin not found in build/; run build_win_arm64.ps1 first")
    cmd = [
        str(exe), str(kmx_path),
        "--m", "4095", "--n", "70", "--degree", "12", "--modulus", "0x1053",
        "--r", "2016", "--shots", str(shots), "--threads", str(threads),
    ]
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        cmd += ["--json", str(json_out)]
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
    report: dict[str, Any] = {
        "exit_code": proc.returncode,
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip(),
    }
    if json_out is not None and json_out.is_file():
        report["metrics"] = json.loads(json_out.read_text(encoding="utf-8"))
    return report


def run_dfthcsos_verify(angle_dir: Path, num_vectors: int, num_angles: int = ORBITALS - 1, json_out: Path | None = None) -> dict[str, Any]:
    exe = find_verifier_bin("dfthcsos_angle_verify_bin")
    if exe is None:
        raise FileNotFoundError("dfthcsos_angle_verify_bin not found in build/; run build_win_arm64.ps1 first")
    cmd = [
        str(exe), str(angle_dir),
        "--num-vectors", str(num_vectors), "--num-angles", str(num_angles),
        "--threads", "8",
    ]
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        cmd += ["--json", str(json_out)]
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
    report: dict[str, Any] = {"exit_code": proc.returncode, "stdout": proc.stdout.strip(), "stderr": proc.stderr.strip()}
    if json_out is not None and json_out.is_file():
        report["metrics"] = json.loads(json_out.read_text(encoding="utf-8"))
    return report


def emit_x86_64_verify_script(out_script: Path, zip_name: str = "v64_submission_all3.zip") -> Path:
    """Emit standalone x86_64 Linux verification harness for official kickmix.so + verifiers."""
    script = f"""#!/usr/bin/env bash
set -euo pipefail
SUB_ZIP="${{1:-{zip_name}}}"
DATA_DIR="${{QUANTUM_COMPETITION_DATA:-$(pwd)/kaggle-contest-data/google-verifiable-quantum-circuit-compilation}}"
WORKDIR="$(mktemp -d)"
trap 'rm -rf "$WORKDIR"' EXIT

echo "=== Verifying $SUB_ZIP against official x86_64 kickmix & verifiers ==="
unzip -q "$SUB_ZIP" -d "$WORKDIR/sub"
PYTHONPATH="$DATA_DIR:${{PYTHONPATH:-}}" python3 - <<'PY' "$WORKDIR/sub" "$DATA_DIR"
import json, sys, zipfile
from pathlib import Path
import numpy as np

sub = Path(sys.argv[1])
data_dir = Path(sys.argv[2])
sys.path.insert(0, str(data_dir))
sys.path.insert(0, str(data_dir / "verifiers"))

import kickmix as km
from invsqrt import verify_submission_invsqrt as v_inv
from dqi import verify_submission_dqi as v_dqi
from dfthcsos import verify as v_df

results = {{}}

if (sub / "invsqrt.kmx").is_file():
    c = km.Circuit.from_file(str(sub / "invsqrt.kmx"), format="kmx")
    r_inv = v_inv.evaluate(c) if hasattr(v_inv, "evaluate") else {{"status": "loaded", "Q": c.num_qubits}}
    results["invsqrt"] = r_inv
    print("[invsqrt]", r_inv)

if (sub / "dqi.kmx").is_file():
    c = km.Circuit.from_file(str(sub / "dqi.kmx"), format="kmx")
    r_dqi = v_dqi.evaluate(c) if hasattr(v_dqi, "evaluate") else {{"status": "loaded", "Q": c.num_qubits}}
    results["dqi"] = r_dqi
    print("[dqi]", r_dqi)

if (sub / "dfthcsos" / "submission.npz").is_file():
    with np.load(sub / "dfthcsos" / "submission.npz") as f:
        U, W, H2_I = f["U"], f["W"], f["H2_I"]
    R, B, _ = U.shape
    print(f"[dfthcsos] Loaded npz R={{R}} B={{B}} C={{W.shape[2]}}")
    fcidump = data_dir / "verifiers" / "dfthcsos" / "FeMoCo76o113e.fcidump"
    results["dfthcsos"] = v_df.verify_submission(sub / "dfthcsos", str(fcidump))
    print("[dfthcsos]", results["dfthcsos"])

print(json.dumps(results, indent=2, default=str))
PY
"""
    out_script.parent.mkdir(parents=True, exist_ok=True)
    out_script.write_text(script, encoding="utf-8", newline="\n")
    return out_script


def validate_submission_zip(zip_path: Path, dfthcsos_q_cap: int = DFTHC_DEFAULT_QUBIT_CAP) -> dict[str, Any]:
    """Perform preflight zip & content validation mirroring Kaggle metric archive rules."""
    errors: list[str] = []
    entries: list[str] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = info.filename
            entries.append(name)
            if name.startswith("__MACOSX") or "/__MACOSX" in name:
                errors.append(f"disallowed __MACOSX entry: {name}")
            if name.startswith("/") or ".." in Path(name).parts:
                errors.append(f"unsafe zip path: {name}")
            mode = info.external_attr >> 16
            if stat.S_ISLNK(mode):
                errors.append(f"symlink disallowed in zip: {name}")

    has_invsqrt = any(e in ("invsqrt.kmx", "invsqrt.kmb") for e in entries)
    if "invsqrt.kmx" in entries and "invsqrt.kmb" in entries:
        errors.append("both invsqrt.kmx and invsqrt.kmb present")
    has_dqi = any(e in ("dqi.kmx", "dqi.kmb") for e in entries)
    if "dqi.kmx" in entries and "dqi.kmb" in entries:
        errors.append("both dqi.kmx and dqi.kmb present")

    df_angles = [e for e in entries if e.startswith("dfthcsos/angle_k_") and e.endswith((".kmx", ".kmb"))]
    stems: dict[str, str] = {}
    for e in df_angles:
        stem = Path(e).stem
        if stem in stems:
            errors.append(f"duplicate dfthcsos stem {stem}: {stems[stem]} and {e}")
        stems[stem] = e

    return {
        "zip_path": str(zip_path),
        "valid": len(errors) == 0,
        "errors": errors,
        "entry_count": len(entries),
        "has_invsqrt": has_invsqrt,
        "has_dqi": has_dqi,
        "has_dfthcsos_npz": "dfthcsos/submission.npz" in entries,
        "dfthcsos_angle_count": len(df_angles),
        "dfthcsos_q_cap": dfthcsos_q_cap,
    }


def try_run_official_metric(zip_path: Path) -> dict[str, Any]:
    missing: list[str] = []
    for mod in ("kickmix", "verifiers", "metric"):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    if missing:
        return {
            "available": False,
            "missing_modules": missing,
            "note": "Install Kaggle competition runtime (kickmix + verifiers + QUANTUM_COMPETITION_DATA) to score end-to-end.",
        }
    import metric  # type: ignore
    import pandas as pd  # type: ignore

    data_dir = os.environ.get("QUANTUM_COMPETITION_DATA", "")
    sub_df = pd.DataFrame([{"id": 0, "file": str(zip_path)}])
    sol_df = pd.DataFrame([{"id": 0}])
    val = float(metric.score(sol_df, sub_df, "file", data_dir=data_dir))
    return {"available": True, "score": val}


def make_synthetic_femoco_npz(out_npz: Path, r: int = 2, b: int = 2, c: int = 2, seed: int = 42) -> Path:
    rng = np.random.default_rng(seed)
    n_sym = ORBITALS * (ORBITALS + 1) // 2
    edges = np.column_stack([np.arange(ORBITALS - 1, dtype=np.int32), np.arange(1, ORBITALS, dtype=np.int32)])
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_npz,
        U=rng.normal(0.0, 0.1, size=(r, b, ORBITALS)).astype(np.float64),
        W=rng.normal(0.0, 0.1, size=(r, b, c)).astype(np.float64),
        H2_I=rng.normal(0.0, 0.1, size=(r, c)).astype(np.float64),
        H1_I=np.array(0.0, dtype=np.float64),
        Hsym_lower=rng.normal(0.0, 0.05, size=(n_sym,)).astype(np.float64),
        tree_edges=edges,
    )
    return out_npz


def build_submission_zip(
    *,
    out_zip: Path,
    invsqrt_kmx: Path | None = None,
    dqi_kmx: Path | None = None,
    dfthcsos_npz: Path | None = None,
    dfthcsos_angle_dir: Path | None = None,
    dfthcsos_q_cap: int = DFTHC_DEFAULT_QUBIT_CAP,
    lower_push_condition: bool = False,
    skip_exhaustive: bool = False,
    dqi_verify: bool = False,
    dfthcsos_verify: bool = False,
    run_official_metric: bool = False,
    report_json: Path | None = None,
) -> dict[str, Any]:
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = REPO_ROOT / "qcc_apex" / "artifacts" / "_kaggle_stage"
    stage_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "out_zip": str(out_zip),
        "lower_push_condition": lower_push_condition,
        "benchmarks": {},
    }

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        if invsqrt_kmx is not None:
            inv_path = invsqrt_kmx
            if lower_push_condition:
                text, n_conv = lower_inline_if_to_push_pop(invsqrt_kmx.read_text(encoding="utf-8"))
                inv_path = stage_dir / "invsqrt_lowered.kmx"
                inv_path.write_text(text, encoding="utf-8")
            else:
                n_conv = 0
            kmx_chk = validate_kmx_file(
                inv_path,
                max_registers=1,
                required_reg0_name="x",
                required_reg0_len=22,
                require_no_inline_if=lower_push_condition,
            )
            inv_report: dict[str, Any] = {"syntax": kmx_chk, "converted_inline_if": n_conv}
            if not skip_exhaustive:
                ex_json = stage_dir / "invsqrt_exhaustive_check.json"
                ex_res = run_exhaustive_invsqrt(inv_path, json_out=ex_json)
                inv_report["exhaustive_4m"] = ex_res
                if ex_res["exit_code"] != 0:
                    raise RuntimeError(f"Benchmark I exhaustive check FAILED: {ex_res['stdout']}")
            if not kmx_chk["valid"]:
                raise RuntimeError(f"Benchmark I syntax check FAILED: {kmx_chk['errors']}")
            zf.write(inv_path, arcname="invsqrt.kmx")
            report["benchmarks"]["invsqrt"] = inv_report

        if dqi_kmx is not None:
            dqi_path = dqi_kmx
            if lower_push_condition:
                text, _ = lower_inline_if_to_push_pop(dqi_kmx.read_text(encoding="utf-8"))
                dqi_path = stage_dir / "dqi_lowered.kmx"
                dqi_path.write_text(text, encoding="utf-8")
            dqi_chk = validate_kmx_file(dqi_path, require_no_inline_if=lower_push_condition)
            if not dqi_chk["valid"]:
                raise RuntimeError(f"Benchmark II syntax check FAILED: {dqi_chk['errors']}")
            dqi_rep: dict[str, Any] = {"syntax": dqi_chk}
            if dqi_verify:
                dq_json = stage_dir / "dqi_verify_check.json"
                dq_res = run_dqi_verify(dqi_path, json_out=dq_json)
                dqi_rep["dqi_mbuc_verify"] = dq_res
                if dq_res["exit_code"] != 0:
                    raise RuntimeError(f"Benchmark II dqi_mbuc_verify FAILED: {dq_res['stdout']}")
            zf.write(dqi_path, arcname="dqi.kmx")
            report["benchmarks"]["dqi"] = dqi_rep

        if dfthcsos_npz is not None:
            clean_npz = stage_dir / "submission.npz"
            npz_chk = export_clean_dfthcsos_npz(dfthcsos_npz, clean_npz)
            if not npz_chk["valid"]:
                raise RuntimeError(f"Benchmark III submission.npz FAILED: {npz_chk['errors']}")
            zf.write(clean_npz, arcname="dfthcsos/submission.npz")
            df_report: dict[str, Any] = {"npz": npz_chk, "angles": []}
            if dfthcsos_angle_dir is not None and dfthcsos_angle_dir.is_dir():
                angle_files = sorted(dfthcsos_angle_dir.glob("angle_k_*.kmx"), key=lambda p: int(p.stem.split("_")[-1]))
                for af in angle_files:
                    achk = validate_kmx_file(af, qubit_cap=dfthcsos_q_cap)
                    if not achk["valid"]:
                        raise RuntimeError(f"DFTHC angle {af} FAILED: {achk['errors']}")
                    zf.write(af, arcname=f"dfthcsos/{af.name}")
                    df_report["angles"].append({"name": af.name, "num_qubits": achk["num_qubits"], "toffolis": achk["toffolis"]})
                if dfthcsos_verify and angle_files:
                    u_r, u_b = int(npz_chk["dims"]["R"]), int(npz_chk["dims"]["B"])
                    num_vectors = ORBITALS + u_r * u_b
                    df_res = run_dfthcsos_verify(
                        dfthcsos_angle_dir, num_vectors=num_vectors, num_angles=ORBITALS - 1,
                        json_out=stage_dir / "dfthcsos_verify_check.json",
                    )
                    df_report["dfthcsos_angle_verify"] = df_res
                    if df_res["exit_code"] != 0:
                        raise RuntimeError(f"Benchmark III dfthcsos_angle_verify FAILED: {df_res['stdout']}")
            report["benchmarks"]["dfthcsos"] = df_report

    x86_script = emit_x86_64_verify_script(out_zip.parent / "verify_on_x86_64_kickmix.sh", zip_name=out_zip.name)
    report["x86_64_verify_script"] = str(x86_script)

    zip_chk = validate_submission_zip(out_zip, dfthcsos_q_cap=dfthcsos_q_cap)
    report["zip_validation"] = zip_chk
    if not zip_chk["valid"]:
        raise RuntimeError(f"Zip validation FAILED: {zip_chk['errors']}")

    if run_official_metric:
        report["official_metric"] = try_run_official_metric(out_zip)

    if report_json is not None:
        report_json.parent.mkdir(parents=True, exist_ok=True)
        report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def pick_best_invsqrt_kmx() -> Path:
    for rel in (
        "qcc_apex/kernels/invsqrt_v43_official_champ.kmx",
        "qcc_apex/kernels/invsqrt_v42_exhaustive_champ.kmx",
        "qcc_apex/kernels/invsqrt_v42_merged_q85_champ.kmx",
        "qcc_apex/kernels/invsqrt_v31_champ.kmx",
    ):
        p = REPO_ROOT / rel
        if p.is_file():
            return p
    raise FileNotFoundError("No invsqrt champ .kmx found under qcc_apex/kernels/")


def main() -> int:
    parser = argparse.ArgumentParser(description="Package & validate Kaggle 161954 submission.zip")
    parser.add_argument("--invsqrt-kmx", type=Path, default=None)
    parser.add_argument("--dqi-kmx", type=Path, default=None)
    parser.add_argument("--dfthcsos-npz", type=Path, default=None)
    parser.add_argument("--dfthcsos-angle-dir", type=Path, default=None)
    parser.add_argument("--dfthcsos-q-cap", type=int, default=DFTHC_DEFAULT_QUBIT_CAP)
    parser.add_argument("--out-zip", type=Path, default=REPO_ROOT / "qcc_apex" / "artifacts" / "submission.zip")
    parser.add_argument("--report-json", type=Path, default=REPO_ROOT / "iterations" / "v62_submission_preflight_report.json")
    parser.add_argument("--lower-push-condition", action="store_true")
    parser.add_argument("--skip-exhaustive", action="store_true")
    parser.add_argument("--dqi-verify", action="store_true")
    parser.add_argument("--dfthcsos-verify", action="store_true")
    parser.add_argument("--run-official-metric", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    inv_kmx = (args.invsqrt_kmx or pick_best_invsqrt_kmx()).resolve()
    dqi_kmx = args.dqi_kmx.resolve() if args.dqi_kmx is not None else None
    df_npz = args.dfthcsos_npz.resolve() if args.dfthcsos_npz is not None else None
    df_angle_dir = args.dfthcsos_angle_dir.resolve() if args.dfthcsos_angle_dir is not None else None
    out_zip = args.out_zip.resolve()
    report_json = args.report_json.resolve()

    if args.self_test:
        synth_npz = REPO_ROOT / "qcc_apex" / "artifacts" / "_kaggle_stage" / "synth_femoco.npz"
        df_npz = make_synthetic_femoco_npz(synth_npz)
        out_zip = REPO_ROOT / "qcc_apex" / "artifacts" / "v62_preflight_test.zip"

        # Verify BOTH inline `if b` AND lowered `PUSH_CONDITION`/`POP_CONDITION` pass exhaustive 4M check!
        lowered_zip = REPO_ROOT / "qcc_apex" / "artifacts" / "v62_preflight_pushpop_test.zip"
        rep_lowered = build_submission_zip(
            out_zip=lowered_zip,
            invsqrt_kmx=inv_kmx,
            dfthcsos_npz=df_npz,
            dfthcsos_q_cap=args.dfthcsos_q_cap,
            lower_push_condition=True,
            skip_exhaustive=args.skip_exhaustive,
            run_official_metric=False,
        )
        rep = build_submission_zip(
            out_zip=out_zip,
            invsqrt_kmx=inv_kmx,
            dqi_kmx=args.dqi_kmx,
            dfthcsos_npz=df_npz,
            dfthcsos_angle_dir=args.dfthcsos_angle_dir,
            dfthcsos_q_cap=args.dfthcsos_q_cap,
            lower_push_condition=False,
            skip_exhaustive=args.skip_exhaustive,
            run_official_metric=args.run_official_metric,
            report_json=None,
        )
        rep["push_pop_roundtrip_check"] = {
            "zip_valid": rep_lowered["zip_validation"]["valid"],
            "converted_inline_if": rep_lowered["benchmarks"]["invsqrt"]["converted_inline_if"],
            "exhaustive_exit_code": rep_lowered["benchmarks"]["invsqrt"].get("exhaustive_4m", {}).get("exit_code"),
        }
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(json.dumps({"status": "SELF_TEST_PASS", "zip": str(out_zip), "push_pop_check": rep["push_pop_roundtrip_check"]}, indent=2))
        return 0

    rep = build_submission_zip(
        out_zip=out_zip,
        invsqrt_kmx=inv_kmx,
        dqi_kmx=dqi_kmx,
        dfthcsos_npz=df_npz,
        dfthcsos_angle_dir=df_angle_dir,
        dfthcsos_q_cap=args.dfthcsos_q_cap,
        lower_push_condition=args.lower_push_condition,
        skip_exhaustive=args.skip_exhaustive,
        dqi_verify=args.dqi_verify,
        dfthcsos_verify=args.dfthcsos_verify,
        run_official_metric=args.run_official_metric,
        report_json=report_json,
    )
    print(json.dumps({"status": "PACKAGE_PASS", "zip_validation": rep["zip_validation"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
