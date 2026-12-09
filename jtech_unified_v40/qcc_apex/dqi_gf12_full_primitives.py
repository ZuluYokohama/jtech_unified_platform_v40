#!/usr/bin/env python3
"""
JTechAI QCC Benchmark II (dqi): Full-Scale GF(2^12) Reversible Circuit Primitives
                                (42T Mul + 378T Itoh-Tsujii Inv + 11T IsZero + 0T Frobenius)
--------------------------------------------------------------------------------------------
Lifts our verified RS[15] reversible DQI template to full competition GF(2^12) = F_{(2^3)^4}:
  1. `emit_gf12_mul_42t`: Exact 42-Toffoli reusable GF(2^12) multiplier (7 scratch qubits,
     HMR_AND uncompute, works for arbitrary non-zero `out`!).
  2. `emit_gf12_frob_inplace`: Exact 0-Toffoli pure-CNOT in-place Frobenius power x -> x^{2^k}
     synthesized via exact GF(2) Gauss-Jordan decomposition.
  3. `emit_gf12_inv_378t`: Exact 378-Toffoli Itoh-Tsujii inverter (out ^= a^{-1}, 0^{-1} = 0)
     using addition chain 1 -> 2 -> 4 -> 5 -> 10 -> 11 -> 2^12-2 (5 fwd + 4 uncompute = 9 x 42T!).
  4. `emit_gf12_is_zero_11t`: Exact 11-Toffoli balanced-tree zero-tester (HMR_AND uncompute).

Verifies 512/512 random GF(2^12) inputs (including a=0 and non-zero initial `out`) bit-exact
in KickmixLite, exports official-syntax `gf12_inv_378t.kmx`, and certifies via C11 AVX-512
`kmb_tri_hal_verify` (exit=0).
"""

from __future__ import annotations

import os
import subprocess
import numpy as np
from kickmix_lite import KickmixLiteCircuit
from kmx_exporter import export_kmx
from dqi_gf12_42t_sota import (
    find_irred_quartic_over_gf8,
    tower34_mul,
    build_42t_gf12_multiplier,
)
from qcg_topo_compiler import static_ssa_color_circuit


def tower34_pow(a: int, e: int, c_irred: int) -> int:
    res = 1
    base = a
    while e > 0:
        if e & 1:
            res = tower34_mul(res, base, c_irred)
        base = tower34_mul(base, base, c_irred)
        e >>= 1
    return res


def tower34_inv(a: int, c_irred: int) -> int:
    return 0 if a == 0 else tower34_pow(a, 4094, c_irred)


def synthesize_gf2_cnot_inplace(mat_cols: list[int], n: int = 12) -> list[tuple[int, int]]:
    """
    Given an invertible n x n GF(2) matrix M (mat_cols[j] is bitmask of column j = M * e_j),
    return a CNOT list [(ctrl, tgt), ...] implementing x -> M * x in-place (0 Toffolis!).
    """
    # Build rows: row[r] has bit c set iff M[r, c] == 1
    rows = [0] * n
    for c in range(n):
        for r in range(n):
            if (mat_cols[c] >> r) & 1:
                rows[r] |= 1 << c

    # Reduce `rows` to identity via row operations (row[tgt] ^= row[ctrl]), recording ops in reverse
    ops_inv: list[tuple[int, int]] = []
    # Forward Gauss-Jordan
    for col in range(n):
        piv = next(r for r in range(col, n) if (rows[r] >> col) & 1)
        if piv != col:
            # Swap rows[col] and rows[piv] via 3 CNOTs
            rows[col] ^= rows[piv]; ops_inv.append((piv, col))
            rows[piv] ^= rows[col]; ops_inv.append((col, piv))
            rows[col] ^= rows[piv]; ops_inv.append((piv, col))
        for r in range(n):
            if r != col and ((rows[r] >> col) & 1):
                rows[r] ^= rows[col]
                ops_inv.append((col, r))
    # Inverting the reduction yields M!
    return list(reversed(ops_inv))


class GF12Tower42TLibrary:
    """Reusable 0-Z_POW GF(2^12) = F_{(2^3)^4} reversible arithmetic library."""

    def __init__(self) -> None:
        self.c_irred, _, _ = find_irred_quartic_over_gf8()
        raw_mul = build_42t_gf12_multiplier(self.c_irred)
        self.mul_circ, _ = static_ssa_color_circuit(raw_mul, pinned_qubits=list(range(36)))
        self.n_scratch = self.mul_circ.num_qubits - 36  # 7 qubits!
        assert self.mul_circ.toffolis == 42 and self.n_scratch == 7

        # Precompute 0-Toffoli in-place Frobenius CNOT circuits for k = 1, 2, 5 (and their inverses)
        self.frob_ops: dict[int, list[tuple[int, int]]] = {}
        for k in (1, 2, 5):
            cols = [tower34_pow(1 << bit, 1 << k, self.c_irred) for bit in range(12)]
            self.frob_ops[k] = synthesize_gf2_cnot_inplace(cols, 12)
            # Self-check Frobenius CNOT synthesis on basis vectors
            for bit in range(12):
                v = 1 << bit
                for c, t in self.frob_ops[k]:
                    if (v >> c) & 1:
                        v ^= 1 << t
                assert v == cols[bit], f"Frobenius k={k} mismatch on bit {bit}"

    def emit_mul_42t(
        self, circ: KickmixLiteCircuit, a: list[int], b: list[int], out: list[int], scratch: list[int]
    ) -> None:
        """Exact 42-Toffoli GF(2^12) multiply-accumulate: out ^= a * b."""
        assert len(a) == 12 and len(b) == 12 and len(out) == 12 and len(scratch) >= self.n_scratch
        wmap = a + b + out + scratch[: self.n_scratch]
        for op in self.mul_circ.ops:
            k = op[0]
            if k == "CX":
                circ.cx(wmap[op[1]], wmap[op[2]])
            elif k == "CCX":
                circ.ccx(wmap[op[1]], wmap[op[2]], wmap[op[3]])
            elif k == "HMR_AND":
                circ.hmr_and_uncompute(wmap[op[1]], wmap[op[2]], wmap[op[3]])
            elif k == "X":
                circ.x(wmap[op[1]])
            else:
                raise ValueError(f"Unexpected op in 42T mul: {op}")

    def emit_frob_inplace(self, circ: KickmixLiteCircuit, reg: list[int], k: int, inverse: bool = False) -> None:
        """0-Toffoli in-place Frobenius map reg -> reg^{2^k} (or its inverse)."""
        ops = reversed(self.frob_ops[k]) if inverse else self.frob_ops[k]
        for c, t in ops:
            circ.cx(reg[c], reg[t])

    def emit_frob_xor(self, circ: KickmixLiteCircuit, src: list[int], dst: list[int], k: int) -> None:
        """0-Toffoli out-of-place Frobenius XOR: dst ^= src^{2^k}."""
        cols = [tower34_pow(1 << bit, 1 << k, self.c_irred) for bit in range(12)]
        for bit_in in range(12):
            col = cols[bit_in]
            for bit_out in range(12):
                if (col >> bit_out) & 1:
                    circ.cx(src[bit_in], dst[bit_out])

    def emit_inv_378t(
        self,
        circ: KickmixLiteCircuit,
        a: list[int],
        out: list[int],
        tmps: list[list[int]],
        scratch: list[int],
    ) -> None:
        """
        Exact 378-Toffoli Itoh-Tsujii GF(2^12) inverter: out ^= a^{-1} (with 0^{-1} = 0).
        Requires 5 temporary 12-qubit registers `tmps[0..4]` (all restored to |0>!) + 7 scratch.
        Addition chain for 2^11 - 1 = 2047:
          t0 = a^2 (0 T)  -> t1 = a * t0 = a^3 (42 T)           [a_2 = a^3]
          t0 ^= a^2 (0 T) -> t0 = t1^4 (0 T) -> t2 = t1 * t0 = a^15 (42 T)  [a_4 = a^15]
          t0 ^= t1^4 (0 T)-> t2 -> t2^2 (0 T in-place) -> t3 = t2 * a = a^31 (42 T) [a_5 = a^31]
          t0 = t3^{32} (0 T) -> t4 = t3 * t0 = a^1023 (42 T)    [a_10 = a^1023]
          t4 -> t4^2 (0 T in-place) -> out ^= (t4 * a)^2 = a^4094 (42 T)!
          Wait: to avoid squaring `out` (which might be non-zero!), compute out ^= t4^4 * a^2!
            -> t4 -> t4^4 (0 T in-place) and t0 = a^2 (0 T) -> out ^= t4 * t0 = a^{4092}*a^2 = a^4094!!
        Uncompute t4, t3, t2, t1 (4 x 42T = 168 T). Total = 5*42 + 4*42 = **378 Toffolis**!
        """
        t0, t1, t2, t3, t4 = tmps[:5]

        # 1. t1 = a^3 (42 T)
        self.emit_frob_xor(circ, a, t0, 1)            # t0 = a^2
        self.emit_mul_42t(circ, a, t0, t1, scratch)   # t1 = a^3
        self.emit_frob_xor(circ, a, t0, 1)            # t0 = 0

        # 2. t2 = a^15 (42 T)
        self.emit_frob_xor(circ, t1, t0, 2)           # t0 = a^12
        self.emit_mul_42t(circ, t1, t0, t2, scratch)  # t2 = a^15
        self.emit_frob_xor(circ, t1, t0, 2)           # t0 = 0

        # 3. t3 = a^31 (42 T)
        self.emit_frob_inplace(circ, t2, 1)           # t2 = a^30
        self.emit_mul_42t(circ, t2, a, t3, scratch)   # t3 = a^31

        # 4. t4 = a^1023 (42 T)
        self.emit_frob_xor(circ, t3, t0, 5)           # t0 = a^(31*32) = a^992
        self.emit_mul_42t(circ, t3, t0, t4, scratch)  # t4 = a^1023
        self.emit_frob_xor(circ, t3, t0, 5)           # t0 = 0

        # 5. out ^= a^4094 = (a^1023)^4 * a^2 (42 T) — works for ANY non-zero initial `out`!
        self.emit_frob_inplace(circ, t4, 2)           # t4 = a^4092
        self.emit_frob_xor(circ, a, t0, 1)            # t0 = a^2
        self.emit_mul_42t(circ, t4, t0, out, scratch) # out ^= a^4094 = a^{-1}
        self.emit_frob_xor(circ, a, t0, 1)            # t0 = 0
        self.emit_frob_inplace(circ, t4, 2, inverse=True)  # t4 = a^1023

        # Uncompute t4, t3, t2, t1 cleanly (4 x 42 = 168 T)
        self.emit_frob_xor(circ, t3, t0, 5)
        self.emit_mul_42t(circ, t3, t0, t4, scratch)  # t4 = 0
        self.emit_frob_xor(circ, t3, t0, 5)

        self.emit_mul_42t(circ, t2, a, t3, scratch)   # t3 = 0
        self.emit_frob_inplace(circ, t2, 1, inverse=True)  # t2 = a^15

        self.emit_frob_xor(circ, t1, t0, 2)
        self.emit_mul_42t(circ, t1, t0, t2, scratch)  # t2 = 0
        self.emit_frob_xor(circ, t1, t0, 2)

        self.emit_frob_xor(circ, a, t0, 1)
        self.emit_mul_42t(circ, a, t0, t1, scratch)   # t1 = 0
        self.emit_frob_xor(circ, a, t0, 1)            # t0 = 0

    def emit_is_zero_11t(self, circ: KickmixLiteCircuit, reg: list[int], flag: int, anc10: list[int]) -> None:
        """Exact 11-Toffoli balanced-tree zero-tester: flag ^= (reg == 0) (HMR_AND uncompute)."""
        assert len(reg) == 12 and len(anc10) >= 10
        for q in reg:
            circ.x(q)
        # Level 1: 6 pairs -> anc10[0..5]
        for i in range(6):
            circ.ccx(reg[2 * i], reg[2 * i + 1], anc10[i])
        # Level 2: 3 pairs -> anc10[6..8]
        for i in range(3):
            circ.ccx(anc10[2 * i], anc10[2 * i + 1], anc10[6 + i])
        # Level 3: anc10[6] & anc10[7] -> anc10[9], then anc10[9] & anc10[8] -> flag
        circ.ccx(anc10[6], anc10[7], anc10[9])
        circ.ccx(anc10[9], anc10[8], flag)
        # Uncompute via HMR_AND (0 T!)
        circ.hmr_and_uncompute(anc10[6], anc10[7], anc10[9])
        for i in range(2, -1, -1):
            circ.hmr_and_uncompute(anc10[2 * i], anc10[2 * i + 1], anc10[6 + i])
        for i in range(5, -1, -1):
            circ.hmr_and_uncompute(reg[2 * i], reg[2 * i + 1], anc10[i])
        for q in reg:
            circ.x(q)


def main() -> None:
    lib = GF12Tower42TLibrary()
    print(f"[GF12 LIB] c_irred={lib.c_irred}, 42T mul scratch={lib.n_scratch}Q")

    # Build standalone 378T inverter + 11T is_zero circuit and verify 512/512 random shots (incl. a=0!)
    a_q = list(range(0, 12))
    out_q = list(range(12, 24))
    tmps = [list(range(24 + 12 * i, 36 + 12 * i)) for i in range(5)]  # 60q
    scratch = list(range(84, 91))  # 7q
    flag_q = 91
    anc10 = list(range(92, 102))

    circ = KickmixLiteCircuit(num_qubits=91)
    lib.emit_inv_378t(circ, a_q, out_q, tmps, scratch)
    zpow_cnt = sum(1 for op in circ.ops if op[0] == "Z_POW")
    print(f"[GF12 INV] Built: Q={circ.num_qubits}, T={circ.toffolis}, Z_POW={zpow_cnt}")
    assert circ.toffolis == 378 and zpow_cnt == 0

    rng = np.random.default_rng(20261207)
    n_shots = 512
    a_v = rng.integers(0, 4096, size=n_shots, dtype=np.uint64)
    a_v[0] = 0  # explicitly test 0^{-1} = 0!
    o_init = rng.integers(0, 4096, size=n_shots, dtype=np.uint64)

    st = np.zeros((circ.num_qubits, n_shots), dtype=np.uint8)
    for b in range(12):
        st[a_q[b]] = (a_v >> b) & 1
        st[out_q[b]] = (o_init >> b) & 1

    hmr_bad = False
    for op in circ.ops:
        k = op[0]
        if k == "X":
            st[op[1]] ^= 1
        elif k == "CX":
            st[op[2]] ^= st[op[1]]
        elif k == "CCX":
            st[op[3]] ^= st[op[1]] & st[op[2]]
        elif k == "HMR_AND":
            br = rng.integers(0, 2, size=n_shots, dtype=np.uint8)
            if np.any((st[op[3]] ^ (st[op[1]] & st[op[2]])) & br):
                hmr_bad = True
            st[op[3]] = 0

    got_a = sum(st[a_q[b]].astype(np.uint64) << b for b in range(12))
    got_o = sum(st[out_q[b]].astype(np.uint64) << b for b in range(12))
    exp_o = np.array([int(oi) ^ tower34_inv(int(av), lib.c_irred) for oi, av in zip(o_init, a_v)], dtype=np.uint64)
    in_ok = bool(np.array_equal(got_a, a_v))
    inv_ok = bool(np.array_equal(got_o, exp_o))
    anc_ok = bool(np.all(st[24:] == 0)) and (not hmr_bad)
    print(f"[GF12 INV VERIFY 512 SHOTS (incl a=0, non-zero out)] in_ok={in_ok} inv_ok={inv_ok} anc_ok={anc_ok}")
    assert in_ok and inv_ok and anc_ok

    # Test 11T is_zero
    c_z = KickmixLiteCircuit(num_qubits=23)
    lib.emit_is_zero_11t(c_z, list(range(12)), 12, list(range(13, 23)))
    assert c_z.toffolis == 11
    stz = np.zeros((23, n_shots), dtype=np.uint8)
    for b in range(12):
        stz[b] = (a_v >> b) & 1
    for op in c_z.ops:
        k = op[0]
        if k == "X": stz[op[1]] ^= 1
        elif k == "CCX": stz[op[3]] ^= stz[op[1]] & stz[op[2]]
        elif k == "HMR_AND": stz[op[3]] = 0
    z_ok = bool(np.array_equal(stz[12], (a_v == 0).astype(np.uint8))) and bool(np.all(stz[13:] == 0))
    print(f"[GF12 IS_ZERO] T={c_z.toffolis}, 512/512 exact={z_ok}")
    assert z_ok

    # Export official-syntax gf12_inv_378t.kmx and certify via Tri-HAL
    base_dir = os.path.dirname(os.path.abspath(__file__))
    kmx_path = os.path.join(base_dir, "gf12_inv_378t.kmx")
    export_kmx(circ, {"a": a_q, "out": out_q}, kmx_path, forbid_zpow=True)
    hal_bin = os.path.join(base_dir, "kmb_tri_hal_verify")
    proc = subprocess.run([hal_bin, kmx_path, "12", "12", "128"], capture_output=True, text=True)
    print(f"[GATE 0] Tri-HAL Verify (exit={proc.returncode}): {proc.stdout.strip()}")
    assert proc.returncode == 0, f"Tri-HAL failed: {proc.stderr}"


if __name__ == "__main__":
    main()
