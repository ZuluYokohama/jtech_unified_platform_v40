#!/usr/bin/env python3
"""
Exact F_{2^k} Bilinear Multiplication -> DIMACS WCNF+XOR Encoder, KMX Exporter, & Solver Driver.
Encodes rank-R tensor decompositions T[i,j,m] = XOR_{r=0..R-1} U[r,i] & V[r,j] & W[r,m]
into modern DIMACS WCNF (`h ... 0` hard clauses + `x ... 0` native GF(2) XOR constraints).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"

PRESET_POLYS = {
    2: 0x7,
    3: 0xB,
    4: 0x13,
    5: 0x25,
    6: 0x43,
    8: 0x11B,
}


def gf2k_mul(a: int, b: int, k: int, poly: int) -> int:
    res = 0
    mask = (1 << k) - 1
    hi = 1 << (k - 1)
    aa = a & mask
    bb = b & mask
    for _ in range(k):
        if bb & 1:
            res ^= aa
        msb = aa & hi
        aa = (aa << 1) & mask
        if msb:
            aa ^= (poly & mask)
        bb >>= 1
    return res & mask


def build_tensor(k: int, poly: int) -> list[list[list[int]]]:
    t = [[[0] * k for _ in range(k)] for _ in range(k)]
    for i in range(k):
        for j in range(k):
            p = gf2k_mul(1 << i, 1 << j, k, poly)
            for m in range(k):
                t[i][j][m] = (p >> m) & 1
    return t


def verify_scheme_exhaustive(u_rows: list[int], v_rows: list[int], w_cols: list[int], k: int, poly: int) -> tuple[int, int]:
    rank = len(u_rows)
    assert len(v_rows) == rank and len(w_cols) == rank
    n = 1 << k
    mask = n - 1
    u_tab = [[(u_rows[r] & a).bit_count() & 1 for r in range(rank)] for a in range(n)]
    v_tab = [[(v_rows[r] & b).bit_count() & 1 for r in range(rank)] for b in range(n)]
    mism = 0
    for a in range(n):
        ua = u_tab[a]
        for b in range(n):
            vb = v_tab[b]
            got = 0
            for r in range(rank):
                if ua[r] & vb[r]:
                    got ^= (w_cols[r] & mask)
            if got != gf2k_mul(a, b, k, poly):
                mism += 1
    return rank, mism


def write_bilinear_wcnf(
    out_path: Path,
    k: int,
    poly: int,
    rank: int,
    sym_break: bool = False,
    seed: dict | None = None,
    fix_uv_only: bool = False,
    drop_rows: int = 0,
) -> dict:
    """Write exact rank-R bilinear WCNF+XOR file and return variable/clause metadata."""
    t_tensor = build_tensor(k, poly)
    n_u = rank * k
    n_v = rank * k
    n_w = rank * k
    off_u = 1
    off_v = off_u + n_u
    off_w = off_v + n_v
    off_p = off_w + n_w
    n_p = rank * k * k
    off_q = off_p + n_p
    n_q = rank * k * k * k
    n_vars = (off_q + n_q) - 1

    def var_u(r: int, i: int) -> int:
        return off_u + r * k + i

    def var_v(r: int, j: int) -> int:
        return off_v + r * k + j

    def var_w(r: int, m: int) -> int:
        return off_w + r * k + m

    def var_p(r: int, i: int, j: int) -> int:
        return off_p + (r * k * k) + i * k + j

    def var_q(r: int, i: int, j: int, m: int) -> int:
        return off_q + (r * k * k * k) + i * k * k + j * k + m

    lines = [
        f"c F_(2^{k}) bilinear multiplication (poly=0x{poly:x}) rank={rank} vars={n_vars}",
    ]
    hard_cnt = 0
    xor_cnt = 0

    for r in range(rank):
        for i in range(k):
            ui = var_u(r, i)
            for j in range(k):
                vj = var_v(r, j)
                pij = var_p(r, i, j)
                lines.append(f"h -{pij} {ui} 0")
                lines.append(f"h -{pij} {vj} 0")
                lines.append(f"h {pij} -{ui} -{vj} 0")
                hard_cnt += 3
                for m in range(k):
                    wm = var_w(r, m)
                    qm = var_q(r, i, j, m)
                    lines.append(f"h -{qm} {pij} 0")
                    lines.append(f"h -{qm} {wm} 0")
                    lines.append(f"h {qm} -{pij} -{wm} 0")
                    hard_cnt += 3

    for i in range(k):
        for j in range(k):
            for m in range(k):
                rhs = t_tensor[i][j][m]
                qlits = [var_q(r, i, j, m) for r in range(rank)]
                if rhs == 0:
                    qlits[0] = -qlits[0]  # DIMACS XOR: -x1 ^ x2 ^ ... == 1 <=> x1 ^ x2 ^ ... == 0
                lines.append("x " + " ".join(str(x) for x in qlits) + " 0")
                xor_cnt += 1

    if sym_break:
        for r in range(rank):
            lines.append("h " + " ".join(str(var_u(r, i)) for i in range(k)) + " 0")
            lines.append("h " + " ".join(str(var_v(r, j)) for j in range(k)) + " 0")
            lines.append("h " + " ".join(str(var_w(r, m)) for m in range(k)) + " 0")
            hard_cnt += 3

    if seed is not None:
        u_rows = seed["u_rows"]
        v_rows = seed["v_rows"]
        w_cols = seed["w_cols"]
        assert len(u_rows) == rank
        keep_rows = rank if fix_uv_only else max(0, rank - drop_rows)
        for r in range(keep_rows):
            for i in range(k):
                bit = (u_rows[r] >> i) & 1
                lines.append(f"h {var_u(r, i) if bit else -var_u(r, i)} 0")
                hard_cnt += 1
            for j in range(k):
                bit = (v_rows[r] >> j) & 1
                lines.append(f"h {var_v(r, j) if bit else -var_v(r, j)} 0")
                hard_cnt += 1
            if not fix_uv_only:
                for m in range(k):
                    bit = (w_cols[r] >> m) & 1
                    lines.append(f"h {var_w(r, m) if bit else -var_w(r, m)} 0")
                    hard_cnt += 1

    header = f"p wcnf {n_vars} {hard_cnt + xor_cnt} 1000000"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join([lines[0], header, *lines[1:]]) + "\n", encoding="utf-8")
    return {
        "path": str(out_path),
        "k": k,
        "poly": f"0x{poly:x}",
        "rank": rank,
        "n_vars": n_vars,
        "hard_clauses": hard_cnt,
        "xor_clauses": xor_cnt,
    }


def export_kmx(scheme: dict, out_kmx: Path, with_hmr: bool = False) -> dict:
    """Export exact 3k+2 qubit, R-CCX quantum circuit (.kmx) from bilinear scheme."""
    k = int(scheme["k"])
    poly = int(scheme["poly"], 16) if isinstance(scheme["poly"], str) else int(scheme["poly"])
    u_rows = [int(x) for x in scheme["u_rows"]]
    v_rows = [int(x) for x in scheme["v_rows"]]
    w_cols = [int(x) for x in scheme["w_cols"]]
    rank, mism = verify_scheme_exhaustive(u_rows, v_rows, w_cols, k, poly)
    assert mism == 0, f"Refusing to export invalid F_(2^{k}) scheme (mism={mism})"

    t_tensor = build_tensor(k, poly)
    a0 = 0
    b0 = k
    c0 = 2 * k
    ta = 3 * k
    tb = 3 * k + 1

    lines = [
        'REGISTER r0 "a"',
        *[f"APPEND_TO_REGISTER q{a0 + i} r0" for i in range(k)],
        'REGISTER r1 "b"',
        *[f"APPEND_TO_REGISTER q{b0 + j} r1" for j in range(k)],
    ]
    if not with_hmr:
        lines.append('REGISTER r2 "out"')
        lines.extend(f"APPEND_TO_REGISTER q{c0 + m} r2" for m in range(k))

    for r in range(rank):
        u_bits = [i for i in range(k) if (u_rows[r] >> i) & 1]
        v_bits = [j for j in range(k) if (v_rows[r] >> j) & 1]
        w_bits = [m for m in range(k) if (w_cols[r] >> m) & 1]
        if not u_bits or not v_bits or not w_bits:
            continue
        for i in u_bits:
            lines.append(f"CX q{a0 + i} q{ta}")
        for j in v_bits:
            lines.append(f"CX q{b0 + j} q{tb}")
        m_main = w_bits[0]
        for mj in w_bits[1:]:
            lines.append(f"CX q{c0 + m_main} q{c0 + mj}")
        lines.append(f"CCX q{ta} q{tb} q{c0 + m_main}")
        for mj in w_bits[1:]:
            lines.append(f"CX q{c0 + m_main} q{c0 + mj}")
        for j in reversed(v_bits):
            lines.append(f"CX q{b0 + j} q{tb}")
        for i in reversed(u_bits):
            lines.append(f"CX q{a0 + i} q{ta}")

    if with_hmr:
        for m in range(k):
            lines.append(f"HMR q{c0 + m} b{m}")
            for i in range(k):
                for j in range(k):
                    if t_tensor[i][j][m]:
                        lines.append(f"CZ q{a0 + i} q{b0 + j} if b{m}")

    out_kmx.parent.mkdir(parents=True, exist_ok=True)
    out_kmx.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"kmx": str(out_kmx), "qubits": 3 * k + 2, "ccx": rank, "with_hmr": with_hmr, "lines": len(lines)}


def run_solver_bench() -> dict:
    """Benchmark relay_bp_core_v45_bin (and time-boxed opencl) on real F_{2^k} WCNF+XOR problems."""
    core_bin = BUILD / ("relay_bp_core_v45_bin.exe" if (BUILD / "relay_bp_core_v45_bin.exe").exists() else "relay_bp_core_v45_bin")
    ocl_bin = BUILD / "relay_bp_opencl_v45_bin.exe"
    wcnf_dir = BUILD / "wcnf_probes"
    wcnf_dir.mkdir(parents=True, exist_ok=True)

    results = []
    # 1) Blind full synthesis for k=2, R=3
    p_k2 = wcnf_dir / "gf2_2_rank3_blind.wcnf"
    meta2 = write_bilinear_wcnf(p_k2, 2, PRESET_POLYS[2], 3, sym_break=True)
    t0 = time.perf_counter()
    pr2 = subprocess.run([str(core_bin), str(p_k2), "--threads", "8", "--iters", "40", "--restarts", "16"],
                         capture_output=True, text=True, check=True)
    results.append({
        "case": "k2_rank3_blind", **meta2,
        "cpu_wall_ms": round((time.perf_counter() - t0) * 1e3, 2),
        "cpu_out": pr2.stdout.strip().splitlines()[-1],
    })

    # 2) Real witnessed schemes for k=3,4,5,6,8 -> W-recovery + 2-row drop recovery
    for k, tag in [(3, "k3"), (4, "k4"), (5, "k5"), (6, "k6"), (8, "k8")]:
        jpath = BUILD / f"gf2_{k}_best.json"
        if not jpath.exists():
            continue
        sch = json.loads(jpath.read_text(encoding="utf-8"))
        rank = len(sch["u_rows"])
        poly = PRESET_POLYS[k]

        p_w = wcnf_dir / f"gf2_{k}_r{rank}_fixuv.wcnf"
        mw = write_bilinear_wcnf(p_w, k, poly, rank, seed=sch, fix_uv_only=True)
        t0 = time.perf_counter()
        try:
            prw = subprocess.run([str(core_bin), str(p_w), "--threads", "8", "--iters", "10", "--restarts", "1"],
                                 capture_output=True, text=True, check=False, timeout=15)
            results.append({
                "case": f"{tag}_r{rank}_fix_uv_recover_w", **mw,
                "rc": prw.returncode,
                "cpu_wall_ms": round((time.perf_counter() - t0) * 1e3, 2),
                "cpu_out": (prw.stdout or prw.stderr).strip().splitlines()[-1],
            })
        except subprocess.TimeoutExpired:
            results.append({
                "case": f"{tag}_r{rank}_fix_uv_recover_w", **mw,
                "rc": -1, "cpu_wall_ms": round((time.perf_counter() - t0) * 1e3, 2), "cpu_out": "TIMEOUT_15S",
            })

        if k <= 6:
            p_d2 = wcnf_dir / f"gf2_{k}_r{rank}_drop2.wcnf"
            md2 = write_bilinear_wcnf(p_d2, k, poly, rank, seed=sch, drop_rows=2)
            t0 = time.perf_counter()
            try:
                prd = subprocess.run([str(core_bin), str(p_d2), "--threads", "8", "--iters", "20", "--restarts", "4"],
                                     capture_output=True, text=True, check=False, timeout=15)
                results.append({
                    "case": f"{tag}_r{rank}_drop2_recover", **md2,
                    "rc": prd.returncode,
                    "cpu_wall_ms": round((time.perf_counter() - t0) * 1e3, 2),
                    "cpu_out": (prd.stdout or prd.stderr).strip().splitlines()[-1],
                })
            except subprocess.TimeoutExpired:
                results.append({
                    "case": f"{tag}_r{rank}_drop2_recover", **md2,
                    "rc": -1, "cpu_wall_ms": round((time.perf_counter() - t0) * 1e3, 2), "cpu_out": "TIMEOUT_15S",
                })

    # 3) Local gf2_8_bilinear_rank23_probe.wcnf generation + 15s time-boxed probe
    p_r23 = BUILD / "gf2_8_bilinear_rank23_probe.wcnf"
    m23 = write_bilinear_wcnf(p_r23, 8, PRESET_POLYS[8], 23, sym_break=True)
    probe_rec = {"case": "gf2_8_rank23_local_probe", **m23}
    t0 = time.perf_counter()
    try:
        pr23 = subprocess.run([str(core_bin), str(p_r23), "--threads", "8", "--iters", "10", "--restarts", "1"],
                              capture_output=True, text=True, timeout=15)
        probe_rec["cpu_rc"] = pr23.returncode
        probe_rec["cpu_wall_ms"] = round((time.perf_counter() - t0) * 1e3, 2)
        probe_rec["cpu_out"] = (pr23.stdout or pr23.stderr).strip().splitlines()[-1]
    except subprocess.TimeoutExpired:
        probe_rec["cpu_rc"] = -1
        probe_rec["cpu_wall_ms"] = round((time.perf_counter() - t0) * 1e3, 2)
        probe_rec["cpu_out"] = "TIMEOUT_15S"

    if ocl_bin.exists():
        t1 = time.perf_counter()
        try:
            procl = subprocess.run([str(ocl_bin), str(p_r23), "--restarts", "64"],
                                   capture_output=True, text=True, timeout=15)
            probe_rec["ocl_rc"] = procl.returncode
            probe_rec["ocl_wall_ms"] = round((time.perf_counter() - t1) * 1e3, 2)
            probe_rec["ocl_out"] = (procl.stdout or procl.stderr).strip().splitlines()[-1]
        except subprocess.TimeoutExpired:
            probe_rec["ocl_rc"] = -1
            probe_rec["ocl_wall_ms"] = round((time.perf_counter() - t1) * 1e3, 2)
            probe_rec["ocl_out"] = "TIMEOUT_15S"
    results.append(probe_rec)

    return {"solver_benchmarks": results}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--poly", type=lambda s: int(s, 0), default=None)
    ap.add_argument("--rank", type=int, default=23)
    ap.add_argument("--out-wcnf", type=Path, default=None)
    ap.add_argument("--sym-break", action="store_true")
    ap.add_argument("--seed-json", type=Path, default=None)
    ap.add_argument("--fix-uv", action="store_true")
    ap.add_argument("--drop-rows", type=int, default=0)
    ap.add_argument("--verify-json", type=Path, default=None)
    ap.add_argument("--export-kmx", nargs=2, metavar=("IN_JSON", "OUT_KMX"))
    ap.add_argument("--with-hmr", action="store_true")
    ap.add_argument("--bench-solver", action="store_true")
    ap.add_argument("--out-bench-json", type=Path, default=None)
    args = ap.parse_args()

    if args.verify_json:
        obj = json.loads(args.verify_json.read_text(encoding="utf-8"))
        k = int(obj["k"])
        poly = int(obj["poly"], 16) if isinstance(obj["poly"], str) else int(obj["poly"])
        rank, mism = verify_scheme_exhaustive(obj["u_rows"], obj["v_rows"], obj["w_cols"], k, poly)
        print(f"[GF2_K_VERIFY] k={k} poly=0x{poly:x} rank={rank} checked={1 << (2 * k)}/{1 << (2 * k)} mismatches={mism}")
        return 0 if mism == 0 else 2

    if args.export_kmx:
        in_j, out_k = Path(args.export_kmx[0]), Path(args.export_kmx[1])
        sch = json.loads(in_j.read_text(encoding="utf-8"))
        info = export_kmx(sch, out_k, with_hmr=args.with_hmr)
        print(f"[EXPORT_KMX] {info}")
        return 0

    if args.bench_solver:
        rep = run_solver_bench()
        for row in rep["solver_benchmarks"]:
            print(f"  [{row['case']}] vars={row['n_vars']} hard={row['hard_clauses']} xor={row['xor_clauses']} -> {row.get('cpu_out', row)}")
        if args.out_bench_json:
            args.out_bench_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_bench_json.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        return 0

    if args.out_wcnf:
        poly = args.poly if args.poly is not None else PRESET_POLYS[args.k]
        seed = json.loads(args.seed_json.read_text(encoding="utf-8")) if args.seed_json else None
        meta = write_bilinear_wcnf(
            args.out_wcnf, args.k, poly, args.rank,
            sym_break=args.sym_break, seed=seed,
            fix_uv_only=args.fix_uv, drop_rows=args.drop_rows,
        )
        print(f"[WCNF] {meta}")
        return 0

    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
