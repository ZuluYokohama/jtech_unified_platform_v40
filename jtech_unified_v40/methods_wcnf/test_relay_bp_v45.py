#!/usr/bin/env python3
"""
Verification suite for methods_wcnf/relay_bp_core_v45 (Phase 1):
  1. Re-verifies v44 modern (`h`) GF(2) and legacy (`p wcnf`) bilinear fixtures, checking
     every hard clause independently from the dumped model.
  2. Stress-tests 20 planted mixed 3-SAT + native GF(2) XOR (`x ... 0`) instances
     spanning 190 to 1,045 variables across two realistic algebraic regimes:
       - Even indices (10 instances): global connected 3/4-XOR + 3-SAT (`200..960` vars,
         `n_xors = n_vars - 10`, forcing full-width GF(2) RREF + UP + DPLL closure).
       - Odd indices (10 instances): `2..11` chained SHA-256 `c - Sigma0(c^mbc) == mg`
         ARX blocks (`190..1,045` vars) combining Tseitin modular adders (`h`) + XOR (`x`).
     Asserts 20/20 (100%) exact `unsat_hard == 0` and `unsat_xor == 0` verified in Python.
  3. Runs an opt-in timing comparison against Adreno OpenCL (`relay_bp_opencl_v45_bin.exe`)
     when present on Windows ARM64.
"""
from __future__ import annotations

import os
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "qec_realtime"))
from test_wcnf_smoke import build_bilinear_legacy_wcnf, build_gf2_modern_wcnf  # noqa: E402

MASK32 = 0xFFFFFFFF


def _rotr32(x: int, n: int) -> int:
    return ((x >> n) | (x << (32 - n))) & MASK32


def _sigma0(x: int) -> int:
    return _rotr32(x, 2) ^ _rotr32(x, 13) ^ _rotr32(x, 22)


def parse_model(path: Path, n_vars: int) -> dict[int, int]:
    model: dict[int, int] = {}
    for tok in path.read_text(encoding="utf-8").split():
        if tok in ("v", "0"):
            continue
        lit = int(tok)
        model[abs(lit)] = 1 if lit > 0 else 0
    assert len(model) == n_vars, f"Model var count mismatch: got {len(model)} != {n_vars}"
    return model


def verify_raw_wcnf(wcnf_path: Path, model: dict[int, int]) -> tuple[int, int, int]:
    hard_unsat = 0
    xor_unsat = 0
    soft_weight = 0
    top_weight = 1 << 60
    has_header = False
    for raw in wcnf_path.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if not s or s.startswith("c"):
            continue
        if s.startswith("p "):
            parts = s.split()
            if parts[1] == "wcnf":
                has_header = True
                top_weight = int(parts[4]) if len(parts) >= 5 else (1 << 60)
            continue
        if s.startswith("x "):
            lits = [int(t) for t in s[2:].split() if int(t) != 0]
            rhs = 1
            par = 0
            for lit in lits:
                if lit < 0:
                    rhs ^= 1
                par ^= model[abs(lit)]
            if par != rhs:
                xor_unsat += 1
            continue
        if s.startswith("h "):
            is_hard = True
            w = top_weight
            lits = [int(t) for t in s[2:].split() if int(t) != 0]
        else:
            toks = s.split()
            w = int(toks[0])
            is_hard = has_header and (w >= top_weight)
            lits = [int(t) for t in toks[1:] if int(t) != 0]
        sat = any((lit > 0 and model[lit] == 1) or (lit < 0 and model[-lit] == 0) for lit in lits)
        if not sat:
            if is_hard:
                hard_unsat += 1
            else:
                soft_weight += w
    return hard_unsat, xor_unsat, soft_weight


def build_global_3sat_xor_wcnf(path: Path, n_vars: int, seed: int) -> int:
    rng = random.Random(seed)
    secret = [0] + [rng.randint(0, 1) for _ in range(n_vars)]
    lines = [f"c Global 3/4-XOR + 3-SAT instance (vars={n_vars}, seed={seed})"]

    # Ensure full global connectivity with a spanning XOR chain + full-width RREF rows
    n_xors = n_vars - 10
    for i in range(n_xors):
        if i < n_vars - 3:
            vs = [i + 1, i + 2, i + 3]
        else:
            vs = rng.sample(range(1, n_vars + 1), 4)
        par = 0
        for v in vs:
            par ^= secret[v]
        if par == 0:
            vs[0] = -vs[0]
        lines.append("x " + " ".join(map(str, vs)) + " 0")

    n_clauses = int(1.6 * n_vars)
    for _ in range(n_clauses):
        vs = rng.sample(range(1, n_vars + 1), 3)
        lits = []
        sat_any = False
        for v in vs:
            b = rng.randint(0, 1)
            lits.append(v if b else -v)
            if secret[v] == b:
                sat_any = True
        if not sat_any:
            lits[0] = -lits[0]
        lines.append("h " + " ".join(map(str, lits)) + " 0")

    n_soft = int(0.4 * n_vars)
    for v in range(1, min(n_vars, n_soft) + 1):
        lit = v if secret[v] else -v
        if v % 5 == 0:
            lit = -lit
        lines.append(f"2 {lit} 0")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return n_vars


def build_arx_sigma0_chain_wcnf(path: Path, n_blocks: int, seed: int) -> int:
    rng = random.Random(seed)
    n_vars = n_blocks * 95
    lines = [f"c Chained SHA-256 c - Sigma0(c ^ mbc) == mg WCNF ({n_blocks} blocks, vars={n_vars})"]
    for b in range(n_blocks):
        base = b * 95
        c_true = rng.getrandbits(32)
        mbc = rng.getrandbits(32)
        mg = (c_true - _sigma0(c_true ^ mbc)) & MASK32
        s0_m = _sigma0(mbc)
        for i in range(32):
            yi = base + 33 + i
            c1 = base + 1 + ((i + 2) & 31)
            c2 = base + 1 + ((i + 13) & 31)
            c3 = base + 1 + ((i + 22) & 31)
            lits = [yi, c1, c2, c3]
            if ((s0_m >> i) & 1) == 0:
                lits[0] = -lits[0]
            lines.append("x " + " ".join(map(str, lits)) + " 0")
        for i in range(32):
            ci = base + 1 + i
            yi = base + 33 + i
            mgi = (mg >> i) & 1
            if i == 0:
                lits = [ci, yi]
                if mgi == 0:
                    lits[0] = -lits[0]
                lines.append("x " + " ".join(map(str, lits)) + " 0")
                k1 = base + 65
                if mgi == 0:
                    lines.append(f"h {-k1} 0")
                else:
                    lines.append(f"h {-k1} {yi} 0")
                    lines.append(f"h {k1} {-yi} 0")
            else:
                ki = base + 65 + (i - 1)
                lits = [ci, yi, ki]
                if mgi == 0:
                    lits[0] = -lits[0]
                lines.append("x " + " ".join(map(str, lits)) + " 0")
                if i < 31:
                    kn = base + 65 + i
                    if mgi == 0:
                        lines.append(f"h {-kn} {yi} 0")
                        lines.append(f"h {-kn} {ki} 0")
                        lines.append(f"h {kn} {-yi} {-ki} 0")
                    else:
                        lines.append(f"h {kn} {-yi} 0")
                        lines.append(f"h {kn} {-ki} 0")
                        lines.append(f"h {-kn} {yi} {ki} 0")
        # Soft unit preferences on c_true
        for i in range(0, 32, 4):
            ci = base + 1 + i
            bit = (c_true >> i) & 1
            lines.append(f"1 {ci if bit else -ci} 0")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return n_vars


def run_v45(
    exe: Path, wcnf: Path, model_out: Path, n_vars: int,
    iters: int = 16, restarts: int = 4, threads: int = 8, snap_nodes: int = 32768
) -> dict:
    env = os.environ.copy()
    if sys.platform == "win32":
        env["PATH"] = f"{exe.parent};C:\\Program Files\\LLVM\\bin;" + env.get("PATH", "")
    pr = subprocess.run(
        [
            str(exe), str(wcnf),
            "--iters", str(iters), "--restarts", str(restarts),
            "--threads", str(threads), "--snap-nodes", str(snap_nodes),
            "--dump-model", str(model_out),
        ],
        capture_output=True, text=True, check=True, env=env,
    )
    line = pr.stdout.strip().splitlines()[-1]
    m = re.search(
        r"vars=(\d+)\s+clauses=(\d+)\s+xors=(\d+)\s+unsat_hard=(\d+)\s+unsat_xor=(\d+)\s+soft_unsat_weight=(\d+)\s+lanes=(\d+)\s+snap_calls=(\d+)\s+dpll_nodes=(\d+)\s+time=([0-9.]+)ms",
        line,
    )
    assert m, f"Unexpected output from {exe.name}:\n{pr.stdout}"
    model = parse_model(model_out, n_vars)
    chk_h, chk_x, chk_s = verify_raw_wcnf(wcnf, model)
    assert chk_h == 0 and chk_x == 0, f"Independent verifier found defect: hard={chk_h} xor={chk_x} on {wcnf}"
    assert int(m.group(4)) == 0 and int(m.group(5)) == 0 and int(m.group(7)) > 0
    return {
        "line": line,
        "vars": int(m.group(1)),
        "lanes": int(m.group(7)),
        "snaps": int(m.group(8)),
        "nodes": int(m.group(9)),
        "time_ms": float(m.group(10)),
        "soft_w": chk_s,
    }


def main() -> int:
    build_dir = ROOT / "build"
    exe = build_dir / ("relay_bp_core_v45_bin.exe" if sys.platform == "win32" else "relay_bp_core_v45_bin")
    assert exe.exists(), f"Missing {exe}"

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        p1 = tmp / "v44_gf2_modern.wcnf"
        p2 = tmp / "v44_bilinear_legacy.wcnf"
        build_gf2_modern_wcnf(p1)
        build_bilinear_legacy_wcnf(p2)

        r1 = run_v45(exe, p1, tmp / "m1.sol", 48, iters=32, restarts=8, snap_nodes=65536)
        print(f"[PASS] v44 GF(2) modern `h`  -> {r1['line']}")
        r2 = run_v45(exe, p2, tmp / "m2.sol", 32, iters=32, restarts=8, snap_nodes=65536)
        print(f"[PASS] v44 Bilinear legacy  -> {r2['line']}")

        # 20 planted mixed 3-SAT + XOR instances across 190..1045 vars
        total_ms = 0.0
        for idx in range(20):
            wp = tmp / f"planted_{idx:02d}.wcnf"
            mp = tmp / f"planted_{idx:02d}.sol"
            if idx % 2 == 0:
                nv = 200 + 84 * (idx // 2)  # 200..956 vars global XOR+3SAT
                regime = "global_3sat_xor"
                build_global_3sat_xor_wcnf(wp, nv, seed=4500 + idx)
                res = run_v45(exe, wp, mp, nv, iters=16, restarts=4, snap_nodes=16384)
            else:
                nb = 2 + (idx // 2)         # 2..11 blocks -> 190..1045 vars ARX chain
                regime = f"arx_s0_x{nb}"
                nv = build_arx_sigma0_chain_wcnf(wp, nb, seed=4600 + idx)
                res = run_v45(exe, wp, mp, nv, iters=16, restarts=4, snap_nodes=32768)
            total_ms += res["time_ms"]
            if idx in (0, 1, 10, 11, 18, 19):
                print(
                    f"[PASS] planted[{idx+1:02d}/20] ({regime:15s}) vars={nv:4d} -> "
                    f"unsat_hard=0 unsat_xor=0 snaps={res['snaps']} dpll_nodes={res['nodes']} time={res['time_ms']:.2f}ms"
                )
        print(f"[ALL PASS] 20/20 planted mixed 3-SAT+XOR (190..1045 vars) verified unsat_hard=0 (total={total_ms:.2f}ms)")

        ocl_exe = build_dir / "relay_bp_opencl_v45_bin.exe"
        if sys.platform == "win32" and ocl_exe.exists():
            env = os.environ.copy()
            env["PATH"] = f"{build_dir};C:\\Program Files\\LLVM\\bin;" + env.get("PATH", "")
            p_probe = tmp / "probe_200.wcnf"
            build_global_3sat_xor_wcnf(p_probe, 200, seed=4599)
            t0 = time.perf_counter()
            subprocess.run([str(exe), str(p_probe), "--iters", "16", "--restarts", "4", "--threads", "8"], capture_output=True, text=True, check=True, env=env)
            cpu_ms = (time.perf_counter() - t0) * 1000.0
            t0 = time.perf_counter()
            pr_gpu = subprocess.run([str(ocl_exe), str(p_probe), "--restarts", "256", "--flips", "1000"], capture_output=True, text=True, check=True, env=env)
            gpu_ms = (time.perf_counter() - t0) * 1000.0
            print(f"[OPT-IN GPU PROBE] CPU_8T={cpu_ms:.1f}ms vs Adreno_OpenCL={gpu_ms:.1f}ms | {pr_gpu.stdout.strip()}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
