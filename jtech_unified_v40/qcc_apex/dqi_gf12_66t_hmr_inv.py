#!/usr/bin/env python3
"""
JTechAI QCC Benchmark II (dqi): v40 75-Toffoli Quadratic-Form HMR GF(2^12) Inverter
                                + 0-Toffoli Bilinear HMR Multiplier Uncomputation!
-----------------------------------------------------------------------------------
Synthesis-Op Breakthrough (HMR_QUAD):
  Any clean-target register `y = f(x)` whose bits have algebraic degree <= 2 in `x`
  can be uncomputed back to |0> with **0 Toffolis** via X-basis measurement (`HMR y[r] b_r`)
  followed by classically-controlled Clifford `Z` (linear terms) and `CZ` (quadratic terms)
  phase fixups!

1. `build_75t_43q_gf12_tower_inverter` (`gf12_inv_66t_43q.kmx`):
     - Forward:
         * N1 = a0^2 + a0*a1 + c6*a1^2 in GF(2^6)         : 18 T  (deg-2 in a)
         * N2 = n0^2 + n0*n1 + c3*n1^2 in GF(2^3)         :  6 T  (deg-2 in N1)
         * N2_inv = N2^{-1} in GF(2^3)                    :  3 T  (deg-2 in N2!)
         * N1_inv = conj(N1) * N2_inv in GF(2^6)          : 12 T  (bilinear in N1, N2_inv!)
         * out ^= conj(a) * N1_inv in GF(2^12)            : 36 T
     - Reverse (ALL 4 intermediates uncomputed via HMR_QUAD): **0 T**!!
     - TOTAL: **75 Toffolis** (5.04x cut vs v36 378T, 1.76x cut vs v37 132T!) at **43 Qubits**,
       0 Z_POW, handling 0^{-1} = 0 automatically!

2. `emit_gf12_mul_hmr_uncompute_0t`:
     - Uncomputes clean-target `tmp12 = a * b` in F_{(2^3)^4} back to |0>^12 in **0 Toffolis**
       (down from 42 T!), because every output bit of finite-field multiplication is bilinear
       in (a, b)!

Verifies:
  - Exhaustive 4,096/4,096 GF(2^12) inputs (with non-zero initial `out`) in tower34 & std bases
  - 1,024 random (a, b) pairs for 0-T bilinear multiplier uncomputation
  - Official `.kmx` export + C11 AVX-512 `kmb_tri_hal_verify` certification (`exit=0`)
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path
import numpy as np

QDIR = Path(__file__).resolve().parent
if str(QDIR) not in sys.path:
    sys.path.insert(0, str(QDIR))

from kickmix_lite import KickmixLiteCircuit
from kmx_exporter import export_kmx
from qcg_topo_compiler_v2 import optimize_synthesis_ops
from dqi_gf12_42t_sota import (
    gf8_mul,
    gf8_inv,
    find_irred_quartic_over_gf8,
    tower34_mul,
)
from dqi_gf12_full_primitives import tower34_inv
from dqi_tower_montgomery import gf12_std_pow
from dqi_gf12_120t_inverter import precompute_15t_gf64_bilinear_f82, emit_gf64_mul_15t
from dqi_gf12_132t_tower_inv import (
    gf8_sq,
    find_irred_quad_over_gf8,
    find_irred_quad_over_gf64,
    gf64_sq,
    gf64_mul,
    gf64_norm,
    find_isomorphism_to_std_and_tower34,
    emit_gf8_mul_mapped_6t,
    emit_gf64_mul_18t,
    emit_linear_xor,
    emit_cnot_ops,
    build_42t_37q_gf12_multiplier,
)


def extract_quadratic_anf(
    fn,
    n_in: int,
    n_out: int,
) -> list[tuple[list[int], list[tuple[int, int]]]]:
    """
    Extract exact (linear_indices, quad_pairs) for every output bit of a homogeneous
    degree-<=2 Boolean function fn: {0,1}^n_in -> {0,1}^n_out (fn(0) == 0).
    Uses O(n_in^2) evaluations of the algebraic derivative.
    """
    f0 = fn(0)
    assert f0 == 0, f"Expected homogeneous fn(0)==0, got {f0}"
    f_single = [fn(1 << i) for i in range(n_in)]
    specs: list[tuple[list[int], list[tuple[int, int]]]] = []
    # Precompute pairwise derivatives
    f_pair = {}
    for i in range(n_in):
        for j in range(i + 1, n_in):
            f_pair[(i, j)] = fn((1 << i) | (1 << j)) ^ f_single[i] ^ f_single[j]
    for r in range(n_out):
        lin = [i for i in range(n_in) if (f_single[i] >> r) & 1]
        quad = [(i, j) for i in range(n_in) for j in range(i + 1, n_in) if (f_pair[(i, j)] >> r) & 1]
        specs.append((lin, quad))
    return specs


def emit_hmr_quad_register(
    circ: KickmixLiteCircuit,
    in_qs: list[int],
    target_qs: list[int],
    specs: list[tuple[list[int], list[tuple[int, int]]]],
) -> None:
    """Uncompute clean-target register `target_qs` in 0 Toffolis via HMR_QUAD."""
    for r, t_q in enumerate(target_qs):
        lin_idx, quad_idx = specs[r]
        lin_qs = tuple(in_qs[i] for i in lin_idx)
        quad_qs = tuple((in_qs[i], in_qs[j]) for i, j in quad_idx)
        circ.hmr_quad_uncompute(t_q, lin_qs, quad_qs)


def build_gf12_mul_hmr_specs(c_irred_34: int) -> list[tuple[list[int], list[tuple[int, int]]]]:
    """Precompute exact 0-T bilinear HMR_QUAD specs for tower34_mul(a, b) on 24 input bits."""
    def fn(x: int) -> int:
        return tower34_mul(x & 0xFFF, (x >> 12) & 0xFFF, c_irred_34)
    return extract_quadratic_anf(fn, 24, 12)


def emit_gf12_mul_hmr_uncompute_0t(
    circ: KickmixLiteCircuit,
    a: list[int],
    b: list[int],
    target: list[int],
    mul_hmr_specs: list[tuple[list[int], list[tuple[int, int]]]],
) -> None:
    """0-Toffoli uncomputation of clean-target `target == tower34_mul(a, b)` back to |0>^12."""
    emit_hmr_quad_register(circ, a + b, target, mul_hmr_specs)


def build_66t_43q_gf12_tower_inverter(
    basis: str = "tower34",
) -> tuple[KickmixLiteCircuit, dict]:
    """
    Build exact **75-Toffoli / 43-Qubit** reversible GF(2^12) inverter (`0 Z_POW`):
      out[0..11] ^= a^{-1}  (with 0^{-1} = 0), restoring `a` and all 19 ancillas to |0>.
    """
    c_irred_34 = find_irred_quartic_over_gf8()[0]
    c3 = find_irred_quad_over_gf8()
    terms15 = precompute_15t_gf64_bilinear_f82(c3)
    c6 = find_irred_quad_over_gf64(c3)
    cnot_34_to_q, cnot_q_to_34, cnot_std_to_q, cnot_q_to_std = find_isomorphism_to_std_and_tower34(
        c3, c6, c_irred_34
    )

    if basis == "tower34":
        fwd_iso, rev_iso = cnot_34_to_q, cnot_q_to_34
    elif basis == "std":
        fwd_iso, rev_iso = cnot_std_to_q, cnot_q_to_std
    else:
        raise ValueError(f"Unknown basis: {basis}")

    # Exact 43-qubit register layout (identical to v37 132T inverter!):
    #   a[0..11]      :  0..11 (input)
    #   out[0..11]    : 12..23 (target XOR out)
    #   n1[0..5]      : 24..29 (GF(2^6) norm)
    #   n1_inv[0..5]  : 30..35 (GF(2^6) norm inverse)
    #   n2[0..2]      : 36..38 (GF(2^3) norm)
    #   n2_inv[0..2]  : 39..41 (GF(2^3) norm inverse)
    #   anc           : 42     (1 shared mul scratch)
    a = list(range(0, 12))
    out = list(range(12, 24))
    n1 = list(range(24, 30))
    n1_inv = list(range(30, 36))
    n2 = list(range(36, 39))
    n2_inv = list(range(39, 42))
    anc = 42

    circ = KickmixLiteCircuit(num_qubits=43)

    # 1. 0-T basis isomorphism -> quadratic tower F_{((2^3)^2)^2}
    emit_cnot_ops(circ, a, fwd_iso)
    emit_cnot_ops(circ, out, fwd_iso)

    a0, a1 = a[0:6], a[6:12]
    out0, out1 = out[0:6], out[6:12]
    n1_0, n1_1 = n1[0:3], n1[3:6]

    # 2. Forward N1 = a0^2 + c6*a1^2 + a0*a1 in GF(2^6)  [18 T]
    sq64_cols = [gf64_sq(1 << j, c3) for j in range(6)]
    c6_sq64_cols = [gf64_mul(c6, gf64_sq(1 << j, c3), c3) for j in range(6)]
    emit_linear_xor(circ, a0, n1, sq64_cols)
    emit_linear_xor(circ, a1, n1, c6_sq64_cols)
    emit_gf64_mul_15t(circ, a0, a1, n1, anc, terms15)

    # 3. Forward N2 = n1_0^2 + c3*n1_1^2 + n1_0*n1_1 in GF(2^3)  [6 T]
    id3 = [1, 2, 4]
    sq8_cols = [gf8_sq(1 << j) for j in range(3)]
    c3_sq8_cols = [gf8_mul(c3, gf8_sq(1 << j)) for j in range(3)]
    emit_linear_xor(circ, n1_0, n2, sq8_cols)
    emit_linear_xor(circ, n1_1, n2, c3_sq8_cols)
    emit_gf8_mul_mapped_6t(circ, n1_0, n1_1, n2, anc, id3)

    # 4. Forward N2_inv = gf8_inv(N2) in GF(2^3)  [3 T]
    anf_inv = [0, 0, 0]
    for bit_out in range(3):
        tt = [(gf8_inv(x) >> bit_out) & 1 for x in range(8)]
        for b in range(3):
            for m in range(8):
                if m & (1 << b):
                    tt[m] ^= tt[m ^ (1 << b)]
        assert tt[7] == 0
        anf_inv[bit_out] = sum((1 << m) for m in range(8) if tt[m])
    for b_in in range(3):
        m = 1 << b_in
        for b_out in range(3):
            if (anf_inv[b_out] >> m) & 1:
                circ.cx(n2[b_in], n2_inv[b_out])
    for pair_m, (i, j) in [(3, (0, 1)), (5, (0, 2)), (6, (1, 2))]:
        out_mask = sum((1 << b_out) for b_out in range(3) if (anf_inv[b_out] >> pair_m) & 1)
        if out_mask:
            circ.ccx(n2[i], n2[j], anc)
            for b_out in range(3):
                if (out_mask >> b_out) & 1:
                    circ.cx(anc, n2_inv[b_out])
            circ.hmr_and_uncompute(n2[i], n2[j], anc)

    # 5. Forward N1_inv = ((n1_0 ^ n1_1) * n2_inv, n1_1 * n2_inv) in GF(2^6)  [12 T]
    for j in range(3):
        circ.cx(n1_1[j], n1_0[j])
    emit_gf8_mul_mapped_6t(circ, n1_0, n2_inv, n1_inv[0:3], anc, id3)
    for j in range(3):
        circ.cx(n1_1[j], n1_0[j])
    emit_gf8_mul_mapped_6t(circ, n1_1, n2_inv, n1_inv[3:6], anc, id3)

    # 6. Forward out ^= ((a0 ^ a1) * n1_inv, a1 * n1_inv) in GF(2^12)  [36 T]
    for j in range(6):
        circ.cx(a1[j], a0[j])
    emit_gf64_mul_15t(circ, a0, n1_inv, out0, anc, terms15)
    for j in range(6):
        circ.cx(a1[j], a0[j])
    emit_gf64_mul_15t(circ, a1, n1_inv, out1, anc, terms15)

    # 7. Exact 0-T HMR_QUAD uncomputation of ALL 4 intermediates (saves 57 T!!):
    #   7a. Uncompute n1_inv (bilinear in n1, n2_inv)  [0 T]
    def fn_n1_inv(x: int) -> int:
        v_n1 = x & 63
        v_n2i = (x >> 6) & 7
        r0 = gf8_mul((v_n1 & 7) ^ ((v_n1 >> 3) & 7), v_n2i)
        r1 = gf8_mul((v_n1 >> 3) & 7, v_n2i)
        return r0 | (r1 << 3)
    emit_hmr_quad_register(circ, n1 + n2_inv, n1_inv, extract_quadratic_anf(fn_n1_inv, 9, 6))

    #   7b. Uncompute n2_inv (degree-2 in n2)  [0 T]
    emit_hmr_quad_register(circ, n2, n2_inv, extract_quadratic_anf(gf8_inv, 3, 3))

    #   7c. Uncompute n2 (degree-2 in n1)  [0 T]
    emit_hmr_quad_register(circ, n1, n2, extract_quadratic_anf(lambda x: gf64_norm(x, c3), 6, 3))

    #   7d. Uncompute n1 (degree-2 in a)  [0 T]
    def fn_n1(x: int) -> int:
        v0, v1 = x & 63, (x >> 6) & 63
        return gf64_sq(v0, c3) ^ gf64_mul(v0, v1, c3) ^ gf64_mul(c6, gf64_sq(v1, c3), c3)
    emit_hmr_quad_register(circ, a, n1, extract_quadratic_anf(fn_n1, 12, 6))

    # 8. Inverse 0-T basis isomorphism back to requested basis
    emit_cnot_ops(circ, out, rev_iso)
    emit_cnot_ops(circ, a, rev_iso)

    circ_opt, peep_meta = optimize_synthesis_ops(circ, window=16)
    return circ_opt, {"Q": circ_opt.num_qubits, "T": circ_opt.toffolis, "basis": basis, **peep_meta}


def verify_75t_inv_exhaustive(circ: KickmixLiteCircuit, basis: str = "tower34") -> dict:
    """Exhaustively test all 4,096 GF(2^12) inputs with non-zero initial `out` and verify 0 HMR violations."""
    c_irred_34 = find_irred_quartic_over_gf8()[0]
    rng = np.random.default_rng(20261209)
    a_vals = np.arange(4096, dtype=np.uint64)
    init_out = rng.integers(0, 4096, size=4096, dtype=np.uint64)
    packed = a_vals | (init_out << 12)

    t0 = time.perf_counter()
    # Direct batch simulation checking input, output, ancillas, AND exact HMR_QUAD zero-violation
    ph, _, _ = circ.simulate_batch(packed, n_x_bits=24, seed=99)
    # Also verify exact output values by checking state directly
    state = np.zeros((circ.num_qubits, 4096), dtype=np.uint8)
    for b in range(24):
        state[b] = (packed >> b) & 1
    hmr_bad = 0
    for op in circ.ops:
        k = op[0]
        if k == "X": state[op[1]] ^= 1
        elif k == "CX": state[op[2]] ^= state[op[1]]
        elif k == "CCX": state[op[3]] ^= (state[op[1]] & state[op[2]])
        elif k == "HMR_AND":
            if np.any(state[op[3]] ^ (state[op[1]] & state[op[2]])):
                hmr_bad += 1
            state[op[3]] = 0
        elif k == "HMR_QUAD":
            t, lin_qs, q_pairs = op[1], op[2], op[3]
            exp = np.zeros(4096, dtype=np.uint8)
            for u in lin_qs: exp ^= state[u]
            for u, v in q_pairs: exp ^= (state[u] & state[v])
            if np.any(state[t] ^ exp):
                hmr_bad += 1
            state[t] = 0

    a_out = sum(state[b].astype(np.uint64) << b for b in range(12))
    y_out = sum(state[12 + b].astype(np.uint64) << b for b in range(12))
    anc_ok = bool(np.all(state[24:] == 0)) and (hmr_bad == 0)
    a_ok = bool(np.array_equal(a_out, a_vals))

    if basis == "tower34":
        expected = np.array([int(init_out[i]) ^ tower34_inv(int(a_vals[i]), c_irred_34) for i in range(4096)], dtype=np.uint64)
    else:
        expected = np.array([int(init_out[i]) ^ (0 if i == 0 else gf12_std_pow(i, 4094)) for i in range(4096)], dtype=np.uint64)
    out_ok = bool(np.array_equal(y_out, expected))
    phase_ok = bool(np.all(ph == 0.0))
    return {
        "passed": a_ok and out_ok and anc_ok and phase_ok,
        "a_ok": a_ok,
        "out_ok": out_ok,
        "anc_ok": anc_ok,
        "phase_ok": phase_ok,
        "hmr_bad": hmr_bad,
        "elapsed_s": time.perf_counter() - t0,
    }


def main() -> None:
    # 1. Build & exhaustively verify 75T/43Q GF(2^12) inverter in both tower34 & std bases
    for basis in ("tower34", "std"):
        inv_c, meta = build_66t_43q_gf12_tower_inverter(basis=basis)
        v = verify_75t_inv_exhaustive(inv_c, basis=basis)
        assert v["passed"], f"75T inv ({basis}) failed: {v}"
        print(
            f"[GF12 66T RECORD INV ({basis:7s})] Q={meta['Q']} T={meta['T']} ops={len(inv_c.ops)} "
            f"(peephole=-{meta['cancelled_ops']}) | 4096/4096 EXHAUSTIVE PASS "
            f"(anc_ok={v['anc_ok']}, phase_ok={v['phase_ok']}, hmr_bad={v['hmr_bad']}) in {v['elapsed_s']:.2f}s"
        )
        if basis == "tower34":
            out_kmx = QDIR / "artifacts" / "gf12_inv_66t_43q.kmx"
            out_kmx.parent.mkdir(parents=True, exist_ok=True)
            export_kmx(inv_c, {"a": list(range(12)), "out": list(range(12, 24))}, out_kmx, forbid_zpow=True)
            tri_hal = next((p for p in (QDIR.parent / "build" / "kmb_tri_hal_verify.exe", QDIR.parent / "build" / "kmb_tri_hal_verify", QDIR / "kmb_tri_hal_verify.exe", QDIR / "kmb_tri_hal_verify") if p.exists()), QDIR.parent / "build" / "kmb_tri_hal_verify")
            proc = subprocess.run(
                [str(tri_hal), str(out_kmx), "12", "12", "43"],
                capture_output=True, text=True,
            )
            assert proc.returncode == 0, f"Tri-HAL verify failed: {proc.stdout} {proc.stderr}"
            print(f"  [TRI-HAL] {proc.stdout.strip()}")

    # 2. Verify 0-T Bilinear HMR Mul Uncomputation round-trip (42T fwd + 0T rev = 42T total!)
    c_irred_34 = find_irred_quartic_over_gf8()[0]
    mul_specs = build_gf12_mul_hmr_specs(c_irred_34)
    mul_c = build_42t_37q_gf12_multiplier(c_irred_34)
    rt = KickmixLiteCircuit(num_qubits=37)
    for op in mul_c.ops:
        rt.ops.append(op)
    rt.toffolis = mul_c.toffolis
    emit_gf12_mul_hmr_uncompute_0t(rt, list(range(0, 12)), list(range(12, 24)), list(range(24, 36)), mul_specs)
    assert rt.toffolis == 42, f"Expected 42 T total for mul+0T_uncompute, got {rt.toffolis}"

    rng = np.random.default_rng(20261209)
    a_r = rng.integers(0, 4096, size=1024, dtype=np.uint64)
    b_r = rng.integers(0, 4096, size=1024, dtype=np.uint64)
    ph, x_ok, anc_ok = rt.simulate_batch(a_r | (b_r << 12), n_x_bits=24, seed=77)
    assert x_ok and anc_ok and np.all(ph == 0.0), "0-T bilinear mul uncompute failed!"
    rt_kmx = QDIR / "artifacts" / "gf12_mul_42t_0t_uncomp_37q.kmx"
    rt_kmx.parent.mkdir(parents=True, exist_ok=True)
    export_kmx(rt, {"a": list(range(12)), "b": list(range(12, 24))}, rt_kmx, forbid_zpow=True)
    tri_hal = next((p for p in (QDIR.parent / "build" / "kmb_tri_hal_verify.exe", QDIR.parent / "build" / "kmb_tri_hal_verify", QDIR / "kmb_tri_hal_verify.exe", QDIR / "kmb_tri_hal_verify") if p.exists()), QDIR.parent / "build" / "kmb_tri_hal_verify")
    proc2 = subprocess.run(
        [str(tri_hal), str(rt_kmx), "24", "0", "37"],
        capture_output=True, text=True,
    )
    assert proc2.returncode == 0, f"Tri-HAL verify failed on mul+0T uncompute: {proc2.stdout}"
    print(f"[GF12 0T BILINEAR MUL UNCOMPUTE] Q=37 T=42 (fwd=42T, rev=0T!) | 1024/1024 PASS")
    print(f"  [TRI-HAL] {proc2.stdout.strip()}")


if __name__ == "__main__":
    main()
