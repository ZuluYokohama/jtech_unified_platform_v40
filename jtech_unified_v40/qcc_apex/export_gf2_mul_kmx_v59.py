#!/usr/bin/env python3
"""
Compile and Tri-HAL Certify Verified GF(2^k) Bilinear Multiplier Schemes -> .kmx (v59)
----------------------------------------------------------------------------------------
Takes any verified (u_rows, v_rows, w_cols) decomposition JSON (`rank = R`) and compiles a
`3*k + 1` qubit, `R`-Toffoli Kickmix circuit (0-T `HMR_AND` uncompute on 1 clean scratch qubit).
Verifies exhaustively (65,536/65,536 for GF(2^8); 144/144 basis + 10,000 random for GF(2^12))
and certifies via both `kmb_tri_hal_verify` (exit=0) and `kmx_verify_v46_bin` (`hmr_phase_errs=0`).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
import numpy as np

QDIR = Path(__file__).resolve().parent
ROOT = QDIR.parent
if str(QDIR) not in sys.path:
    sys.path.insert(0, str(QDIR))
if str(ROOT / "methods_wcnf") not in sys.path:
    sys.path.insert(0, str(ROOT / "methods_wcnf"))

from kickmix_lite import KickmixLiteCircuit
from kmx_exporter import export_kmx
from gf2_bilinear_wcnf import gf2k_mul


def compile_bilinear_scheme(k_bits: int, u_rows: list[int], v_rows: list[int], w_cols: list[int]) -> KickmixLiteCircuit:
    assert len(u_rows) == len(v_rows) == len(w_cols)
    a = list(range(0, k_bits))
    b = list(range(k_bits, 2 * k_bits))
    out = list(range(2 * k_bits, 3 * k_bits))
    anc_a = 3 * k_bits
    anc_b = 3 * k_bits + 1
    anc_p = 3 * k_bits + 2
    # Wait: if we have 1 linear-form scratch for a, 1 for b, and 1 product scratch (or reuse anc_p?),
    # let's check: to minimize qubits to 3*k + 3 (27Q for k=8, 39Q for k=12) OR 3*k + 1 if using single-var fast paths:
    # Actually: a_lin in anc_a, b_lin in anc_b, CCX(anc_a, anc_b, anc_p), CX(anc_p, out[m]), HMR_AND(anc_a, anc_b, anc_p),
    # then uncompute anc_b and anc_a!
    # Wait: can we do 3*k + 1 using in-place CNOT tree into one bit of `a` & `b` and restore? YES (just like dqi_gf12_132t_tower_inv)!
    # Even cleaner: pick lowest set bit of u_mask (`p_a`) and lowest set bit of v_mask (`p_b`):
    # XOR all OTHER set bits of u_mask into `a[p_a]`, all OTHER set bits of v_mask into `b[p_b]`,
    # CCX(a[p_a], b[p_b], anc), fanout CX(anc, out[m]), HMR_AND(a[p_a], b[p_b], anc), restore `b[p_b]` & `a[p_a]`!
    # ZERO extra linear ancillas -> strictly **Q = 3*k + 1** (`25 Q` for GF(2^8), `37 Q` for GF(2^12)!)!!
    circ = KickmixLiteCircuit(num_qubits=3 * k_bits + 1)
    anc = 3 * k_bits
    for u_m, v_m, w_m in zip(u_rows, v_rows, w_cols):
        if u_m == 0 or v_m == 0 or w_m == 0:
            continue
        u_bits = [i for i in range(k_bits) if (u_m >> i) & 1]
        v_bits = [i for i in range(k_bits) if (v_m >> i) & 1]
        w_bits = [i for i in range(k_bits) if (w_m >> i) & 1]
        pa = u_bits[0]
        pb = v_bits[0]
        for ua in u_bits[1:]:
            circ.cx(a[ua], a[pa])
        for vb in v_bits[1:]:
            circ.cx(b[vb], b[pb])
        circ.ccx(a[pa], b[pb], anc)
        for om in w_bits:
            circ.cx(anc, out[om])
        circ.hmr_and_uncompute(a[pa], b[pb], anc)
        for vb in reversed(v_bits[1:]):
            circ.cx(b[vb], b[pb])
        for ua in reversed(u_bits[1:]):
            circ.cx(a[ua], a[pa])
    return circ


def verify_and_export(json_path: Path, out_kmx: Path, batch_checks: int = 64) -> dict:
    data = json.loads(json_path.read_text(encoding="utf-8-sig"))
    k = int(data["k"])
    poly = int(data["poly"], 0) if isinstance(data["poly"], str) else int(data["poly"])
    u_rows = [int(x) for x in data["u_rows"]]
    v_rows = [int(x) for x in data["v_rows"]]
    w_cols = [int(x) for x in data["w_cols"]]

    circ = compile_bilinear_scheme(k, u_rows, v_rows, w_cols)
    assert circ.num_qubits == 3 * k + 1
    assert circ.toffolis == len(u_rows)

    # Simulate in kickmix_lite
    if k == 8:
        a_grid = np.repeat(np.arange(256, dtype=np.uint64), 256)
        b_grid = np.tile(np.arange(256, dtype=np.uint64), 256)
    else:
        basis_a = [1 << i for i in range(k) for _ in range(k)]
        basis_b = [1 << j for _ in range(k) for j in range(k)]
        rng = np.random.default_rng(59)
        ra = rng.integers(0, 1 << k, size=10000, dtype=np.uint64)
        rb = rng.integers(0, 1 << k, size=10000, dtype=np.uint64)
        a_grid = np.concatenate([np.array(basis_a, dtype=np.uint64), ra])
        b_grid = np.concatenate([np.array(basis_b, dtype=np.uint64), rb])

    packed_ab = a_grid | (b_grid << k)
    phase, ab_ok, anc_ok = circ.simulate_batch(packed_ab, n_x_bits=2 * k, seed=59)
    assert ab_ok, "Input (a, b) corrupted!"
    # Note: out is qubits 2*k..3*k-1, so simulate_batch puts out into anc check; let's verify out directly!
    # Re-run custom check tracking out separately from anc!
    n = len(packed_ab)
    st = np.zeros((circ.num_qubits, n), dtype=np.uint8)
    for i in range(k):
        st[i] = (a_grid >> i) & 1
        st[k + i] = (b_grid >> i) & 1
    hmr_bad = 0
    for op in circ.ops:
        opk = op[0]
        if opk == "CX":
            st[op[2]] ^= st[op[1]]
        elif opk == "CCX":
            st[op[3]] ^= st[op[1]] & st[op[2]]
        elif opk == "HMR_AND":
            if np.any(st[op[3]] ^ (st[op[1]] & st[op[2]])):
                hmr_bad += 1
            st[op[3]] = 0
    a_out = sum(st[i].astype(np.uint64) << i for i in range(k))
    b_out = sum(st[k + i].astype(np.uint64) << i for i in range(k))
    got_out = sum(st[2 * k + i].astype(np.uint64) << i for i in range(k))
    exp_out = np.array([gf2k_mul(int(aa), int(bb), k, poly) for aa, bb in zip(a_grid, b_grid)], dtype=np.uint64)
    assert np.array_equal(a_out, a_grid) and np.array_equal(b_out, b_grid)
    assert np.array_equal(got_out, exp_out), "GF(2^k) product mismatch in Kickmix simulation!"
    assert np.all(st[3 * k :] == 0) and hmr_bad == 0, f"Dirty ancilla or HMR violation! hmr_bad={hmr_bad}"

    out_kmx.parent.mkdir(parents=True, exist_ok=True)
    export_kmx(
        circ,
        {"a": list(range(k)), "b": list(range(k, 2 * k)), "out": list(range(2 * k, 3 * k))},
        out_kmx,
        forbid_zpow=True,
    )

    tri_hal = ROOT / "build" / "kmb_tri_hal_verify.exe"
    v46_bin = ROOT / "build" / "kmx_verify_v46_bin.exe"
    p_tri = subprocess.run(
        [str(tri_hal), str(out_kmx), str(2 * k), str(k), str(batch_checks)],
        capture_output=True, text=True, check=True,
    )
    p_v46 = subprocess.run(
        [str(v46_bin), str(out_kmx), str(batch_checks)],
        capture_output=True, text=True, check=True,
    )
    return {
        "k": k,
        "poly": f"0x{poly:x}",
        "Q": circ.num_qubits,
        "T": circ.toffolis,
        "verified_pairs": int(n),
        "kmx": str(out_kmx),
        "tri_hal": p_tri.stdout.strip(),
        "kmx_v46": p_v46.stdout.strip(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("json_path", type=Path)
    ap.add_argument("out_kmx", type=Path)
    ap.add_argument("--batches", type=int, default=64)
    args = ap.parse_args()
    res = verify_and_export(args.json_path, args.out_kmx, batch_checks=args.batches)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
