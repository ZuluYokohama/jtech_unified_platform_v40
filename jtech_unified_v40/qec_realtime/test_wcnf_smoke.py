#!/usr/bin/env python3
"""
Smoke test for qec_realtime/wcnf_relay_bp_v44.c on synthetic GF(2) & bilinear WCNF instances.
Tests both `h <lits> 0` (modern MaxSAT) and `p wcnf <vars> <clauses> <top>` formats.
"""
from __future__ import annotations

import os
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def _xor3_clauses(v1: int, v2: int, v3: int, rhs: int) -> list[tuple[int, int, int]]:
    """Return 4 3-SAT clauses enforcing x_v1 ^ x_v2 ^ x_v3 == rhs."""
    clauses = []
    for b1 in (0, 1):
        for b2 in (0, 1):
            for b3 in (0, 1):
                if (b1 ^ b2 ^ b3) != rhs:
                    l1 = -v1 if b1 else v1
                    l2 = -v2 if b2 else v2
                    l3 = -v3 if b3 else v3
                    clauses.append((l1, l2, l3))
    return clauses


def _tseitin_and_clauses(z: int, x: int, y: int) -> list[tuple[int, ...]]:
    """Hard clauses enforcing z == (x & y)."""
    return [
        (-z, x),
        (-z, y),
        (z, -x, -y),
    ]


def build_gf2_modern_wcnf(path: Path, seed: int = 44) -> None:
    rng = random.Random(seed)
    n_vars = 48
    secret = [rng.randint(0, 1) for _ in range(n_vars + 1)]
    lines = [f"c Synthetic 48-var GF(2) parity WCNF (modern h <lits> 0 format)"]
    # Guarantee full satisfiability with random 3-XOR parity checks planted at secret
    for _ in range(44):
        a, b, c = rng.sample(range(1, n_vars + 1), 3)
        rhs = secret[a] ^ secret[b] ^ secret[c]
        for l1, l2, l3 in _xor3_clauses(a, b, c, rhs):
            lines.append(f"h {l1} {l2} {l3} 0")
    # Add unit soft preferences (some opposing secret to exercise soft weights)
    for v in range(1, n_vars + 1):
        lit = v if secret[v] else -v
        if v % 5 == 0:
            lit = -lit
        lines.append(f"3 {lit} 0")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_bilinear_legacy_wcnf(path: Path, seed: int = 144) -> None:
    rng = random.Random(seed)
    # 8 + 8 input bits, 16 bilinear AND terms z_k = x_i & y_j -> 32 vars total
    x = [0] + [rng.randint(0, 1) for _ in range(8)]
    y = [0] + [rng.randint(0, 1) for _ in range(8)]
    hard: list[tuple[int, ...]] = []
    z_vals = [0] * 33
    z_idx = 17
    for i in range(1, 5):
        for j in range(1, 5):
            xi = i
            yj = 8 + j
            z_vals[z_idx] = x[i] & y[j]
            hard.extend(_tseitin_and_clauses(z_idx, xi, yj))
            z_idx += 1
    # Linear GF(2) outputs coupling the bilinear terms
    all_bits = [0] + x[1:] + y[1:] + z_vals[17:33]
    for _ in range(16):
        a, b, c = rng.sample(range(17, 33), 3)
        rhs = all_bits[a] ^ all_bits[b] ^ all_bits[c]
        hard.extend(_xor3_clauses(a, b, c, rhs))

    soft: list[tuple[int, int]] = [(5, (v if all_bits[v] else -v)) for v in range(1, 17)]
    top = 1000
    n_clauses = len(hard) + len(soft)
    lines = [f"c Synthetic GF(2) bilinear AND-gate WCNF (legacy p wcnf)", f"p wcnf 32 {n_clauses} {top}"]
    for cl in hard:
        lines.append(f"{top} " + " ".join(map(str, cl)) + " 0")
    for w, lit in soft:
        lines.append(f"{w} {lit} 0")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_solver(exe: Path, wcnf: Path) -> dict:
    env = os.environ.copy()
    if sys.platform == "win32":
        env["PATH"] = f"{exe.parent};C:\\Program Files\\LLVM\\bin;" + env.get("PATH", "")
    pr = subprocess.run([str(exe), str(wcnf), "32", "200000"], capture_output=True, text=True, check=True, env=env)
    line = pr.stdout.strip().splitlines()[-1]
    m = re.search(r"vars=(\d+)\s+clauses=(\d+)\s+unsat_hard=(\d+)\s+soft_unsat_weight=(\d+)\s+time=([0-9.]+)ms", line)
    assert m, f"Unexpected WCNF output: {pr.stdout}"
    return {
        "line": line,
        "vars": int(m.group(1)),
        "clauses": int(m.group(2)),
        "unsat_hard": int(m.group(3)),
        "soft_unsat_weight": int(m.group(4)),
        "time_ms": float(m.group(5)),
    }


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    exe = root / "build" / ("wcnf_relay_bp_v44_bin.exe" if sys.platform == "win32" else "wcnf_relay_bp_v44_bin")
    assert exe.exists(), f"Missing WCNF solver binary: {exe}"

    with tempfile.TemporaryDirectory() as td:
        p1 = Path(td) / "synthetic_gf2_modern.wcnf"
        p2 = Path(td) / "synthetic_bilinear_legacy.wcnf"
        build_gf2_modern_wcnf(p1)
        build_bilinear_legacy_wcnf(p2)

        r1 = run_solver(exe, p1)
        assert r1["unsat_hard"] == 0, f"Modern WCNF failed hard constraints: {r1}"
        print(f"[PASS] GF(2) modern `h` WCNF -> {r1['line']}")

        r2 = run_solver(exe, p2)
        assert r2["unsat_hard"] == 0, f"Legacy bilinear WCNF failed hard constraints: {r2}"
        print(f"[PASS] Bilinear legacy `p wcnf` -> {r2['line']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
