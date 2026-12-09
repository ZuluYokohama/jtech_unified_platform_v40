#!/usr/bin/env python3
"""
JTechAI QCC v49 RECORD: Exact 120-Toffoli / 43-Qubit GF(2^12) Reversible Inverter
                        (Beats our 132T inverter by -12T & 378T Itoh-Tsujii by 3.15x!)
--------------------------------------------------------------------------------------
Breaks the 132-Toffoli GF(2^12) inversion barrier by replacing the 18-Toffoli GF(2^6)
Karatsuba multiplier (3 x 6T over GF(8)) with an **exact 15-Toffoli / 19-Qubit**
5-point Toom-Cook multiplier over GF(4) (`F_{(2^2)^3} = GF(4)[z]/(z^3 + z + w)`):
  - |GF(4)| = 4 -> 5 evaluation points {0, 1, w, w^2, inf} for deg-2 x deg-2 (deg-4, 5 coeffs)!
  - 5 x 3T (GF(4) Karatsuba) = **15 Toffolis** (1 clean ancilla via HMR_AND, direct Lagrange fanout!)
  - Exact 0-Toffoli CNOT isomorphism between F_{(2^2)^3} and F_{(2^3)^2} = GF(8)[y]/(y^2+y+c3)!
  - Cost breakdown of `gf12_inv_120t_43q.kmx`:
      * N1 = a0^2 + a0*a1 + c6*a1^2 in GF(64) : 15 T  (was 18 T)
      * N1_inv in GF(64) (3T GF(8) ANF inv)   : 30 T
      * out ^= (a0^a1, a1) * N1_inv           : 30 T  (2 x 15 T, was 36 T)
      * Uncompute N1_inv (30T) + N1 (15T)     : 45 T  (was 48 T)
      GRAND TOTAL = **120 Toffolis, 43 Qubits, 0 Z_POW**!!

Exhaustively verified on ALL 4,096 / 4,096 inputs (incl. 0^{-1}=0 & non-zero `out`)
+ certified via C11 AVX-512 `kmb_tri_hal_verify` (exit=0)!
"""

from __future__ import annotations

import os
import subprocess
import time
import numpy as np
from kickmix_lite import KickmixLiteCircuit
from kmx_exporter import export_kmx
from dqi_gf12_42t_sota import find_irred_quartic_over_gf8
from dqi_gf12_full_primitives import tower34_inv, synthesize_gf2_cnot_inplace
from dqi_gf12_132t_tower_inv import (
    find_irred_quad_over_gf8,
    find_irred_quad_over_gf64,
    gf64_mul,
    gf64_sq,
    find_isomorphism_to_std_and_tower34,
    emit_gf64_inv_36t,
    emit_linear_xor,
    emit_cnot_ops,
    sim_verify_circuit,
)


# ---------------------------------------------------------------------------
# 1. Exact 15-Toffoli / 19-Qubit GF(2^6) = GF(4)[z]/(z^3 + z + w) Multiplier
# ---------------------------------------------------------------------------

def gf4_mul(a: int, b: int) -> int:
    a0, a1 = a & 1, (a >> 1) & 1
    b0, b1 = b & 1, (b >> 1) & 1
    m0 = a0 & b0
    m1 = a1 & b1
    m2 = (a0 ^ a1) & (b0 ^ b1)
    return (m0 ^ m1) | ((m2 ^ m0) << 1)


def gf4_inv(a: int) -> int:
    return [0, 1, 3, 2][a]


def gf64_f43_mul(a: int, b: int) -> int:
    """Multiply in F_{(2^2)^3} = GF(4)[z]/(z^3 + z + w), w = 2 in GF(4)."""
    pa = [(a >> (2 * i)) & 3 for i in range(3)]
    pb = [(b >> (2 * i)) & 3 for i in range(3)]
    pr = [0] * 5
    for i in range(3):
        for j in range(3):
            pr[i + j] ^= gf4_mul(pa[i], pb[j])
    # Reduce mod z^3 = z + w:
    #   z^3 -> z + w
    #   z^4 -> z^2 + w*z
    c3, c4 = pr[3], pr[4]
    r0 = pr[0] ^ gf4_mul(c3, 2)
    r1 = pr[1] ^ gf4_mul(c4, 2)
    r2 = pr[2]
    return r0 | (r1 << 2) | (r2 << 4)


def find_gf64_iso_f43_to_f82(c3: int) -> tuple[list[int], list[int]]:
    """Find exact GF(2)-linear isomorphism M: F_{(2^2)^3} -> F_{(2^3)^2} (6x6 bitmasks)."""
    # Find element r in F_{(2^3)^2} satisfying r^3 + r + w_img = 0 where w_img^2 + w_img + 1 = 0
    # First find w_img in F_{(2^3)^2} with w_img^2 ^ w_img == 1 (non-trivial cube root of unity)
    w_cands = [x for x in range(2, 64) if (gf64_sq(x, c3) ^ x) == 1]
    assert len(w_cands) == 2
    for w_img in w_cands:
        for z_img in range(1, 64):
            z2 = gf64_mul(z_img, z_img, c3)
            z3 = gf64_mul(z2, z_img, c3)
            if (z3 ^ w_img) == 0:
                # Basis of F_{(2^2)^3}: [1, w, z, wz, z^2, wz^2]
                cols = [
                    1,
                    w_img,
                    z_img,
                    gf64_mul(w_img, z_img, c3),
                    z2,
                    gf64_mul(w_img, z2, c3),
                ]
                # Verify full 64x64 isomorphism!
                def apply_m(x: int) -> int:
                    out = 0
                    for b in range(6):
                        if (x >> b) & 1:
                            out ^= cols[b]
                    return out
                if len({apply_m(x) for x in range(64)}) == 64:
                    ok = all(
                        apply_m(gf64_f43_mul(a, b)) == gf64_mul(apply_m(a), apply_m(b), c3)
                        for a in range(64) for b in range(64)
                    )
                    if ok:
                        # Invert 6x6 matrix `cols` -> `inv_cols`
                        inv_map = {apply_m(x): x for x in range(64)}
                        inv_cols = [inv_map[1 << b] for b in range(6)]
                        return cols, inv_cols
    raise RuntimeError("No GF(64) isomorphism found")


def precompute_15t_gf64_bilinear_f82(c3: int) -> list[tuple[int, int, int]]:
    """
    Precompute the exact 15 bilinear rank-1 terms `(mask_a6, mask_b6, mask_out6)`
    DIRECTLY in the `F_{(2^3)^2}` basis (zero basis-conversion gates needed!!):
      gf64_mul(a, b, c3) == XOR_{t=0..14} (parity(a & ma) & parity(b & mb)) * om
    """
    cols_43_to_82, cols_82_to_43 = find_gf64_iso_f43_to_f82(c3)

    # 5 evaluation points in GF(4) U {inf}: {0, 1, 2, 3, inf}
    # Build 5x5 Vandermonde matrix over GF(4) and invert
    V = []
    for x in range(4):
        row, pw = [], 1
        for _ in range(5):
            row.append(pw)
            pw = gf4_mul(pw, x)
        V.append(row)
    V.append([0, 0, 0, 0, 1])

    # Gauss-Jordan inverse over GF(4)
    A = [row[:] + [1 if i == j else 0 for j in range(5)] for i, row in enumerate(V)]
    for col in range(5):
        piv = next(r for r in range(col, 5) if A[r][col] != 0)
        A[col], A[piv] = A[piv], A[col]
        inv_p = gf4_inv(A[col][col])
        A[col] = [gf4_mul(x, inv_p) for x in A[col]]
        for r in range(5):
            if r != col and A[r][col] != 0:
                fac = A[r][col]
                A[r] = [A[r][j] ^ gf4_mul(fac, A[col][j]) for j in range(10)]
    V_inv = [row[5:] for row in A]

    # Reduction of z^d mod (z^3 + z + w) for d = 0..4
    z_red = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [2, 0, 0], [0, 2, 0]]
    L_red = []
    for k in range(5):
        pk = [0, 0, 0]
        for d in range(5):
            c = V_inv[d][k]
            if c:
                for j in range(3):
                    pk[j] ^= gf4_mul(c, z_red[d][j])
        L_red.append(pk)

    # 3 bilinear terms of GF(4) mul: (ma2, mb2, om2)
    bf4 = [(0b01, 0b01, 0b11), (0b10, 0b10, 0b01), (0b11, 0b11, 0b10)]

    # Pull back input masks and push forward output masks directly into F_{(2^3)^2} basis!
    terms_82 = []
    for k in range(5):
        w = [1, k, gf4_mul(k, k)] if k < 4 else [0, 0, 1]
        # eval_masks_43[r] (r in 0,1): 6-bit mask in F_{(2^2)^3}
        eval_43 = [0, 0]
        for i in range(3):
            if w[i]:
                for bi in range(2):
                    pr = gf4_mul(w[i], 1 << bi)
                    for bo in range(2):
                        if (pr >> bo) & 1:
                            eval_43[bo] |= 1 << (2 * i + bi)
        # out_fanout_43[bi]: 6-bit value in F_{(2^2)^3}
        out_43 = [0, 0]
        for bi in range(2):
            v = 1 << bi
            m6 = 0
            for j in range(3):
                m6 |= gf4_mul(L_red[k][j], v) << (2 * j)
            out_43[bi] = m6

        for ma2, mb2, om2 in bf4:
            ma_43 = (eval_43[0] if (ma2 & 1) else 0) ^ (eval_43[1] if (ma2 & 2) else 0)
            mb_43 = (eval_43[0] if (mb2 & 1) else 0) ^ (eval_43[1] if (mb2 & 2) else 0)
            om_43 = (out_43[0] if (om2 & 1) else 0) ^ (out_43[1] if (om2 & 2) else 0)

            # Map input parity masks via transpose of cols_82_to_43:
            # parity(M_82_to_43(x) & mask_43) == parity(x & mask_82)
            ma_82 = 0
            mb_82 = 0
            for b in range(6):
                if bin(cols_82_to_43[b] & ma_43).count("1") & 1:
                    ma_82 |= 1 << b
                if bin(cols_82_to_43[b] & mb_43).count("1") & 1:
                    mb_82 |= 1 << b
            # Map output vector via cols_43_to_82
            om_82 = 0
            for b in range(6):
                if (om_43 >> b) & 1:
                    om_82 ^= cols_43_to_82[b]
            terms_82.append((ma_82, mb_82, om_82))

    # Exhaustive 64 x 64 = 4,096 pair verification!
    for a in range(64):
        for b in range(64):
            acc = 0
            for ma, mb, om in terms_82:
                if (bin(a & ma).count("1") & 1) & (bin(b & mb).count("1") & 1):
                    acc ^= om
            assert acc == gf64_mul(a, b, c3), f"15T GF64 bilinear mismatch at {a},{b}"
    return terms_82


def emit_gf64_mul_15t(
    circ: KickmixLiteCircuit,
    a: list[int],
    b: list[int],
    out: list[int],
    anc: int,
    terms15: list[tuple[int, int, int]],
) -> None:
    """Exact 15-Toffoli GF(2^6) multiplier directly in F_{(2^3)^2} basis (1 clean ancilla via HMR_AND!)."""
    for ma, mb, om in terms15:
        ab = [i for i in range(6) if (ma >> i) & 1]
        bb = [i for i in range(6) if (mb >> i) & 1]
        ob = [i for i in range(6) if (om >> i) & 1]
        pa, pb = ab[0], bb[0]
        for q in ab[1:]:
            circ.cx(a[q], a[pa])
        for q in bb[1:]:
            circ.cx(b[q], b[pb])
        circ.ccx(a[pa], b[pb], anc)
        for q in ob:
            circ.cx(anc, out[q])
        circ.hmr_and_uncompute(a[pa], b[pb], anc)
        for q in reversed(bb[1:]):
            circ.cx(b[q], b[pb])
        for q in reversed(ab[1:]):
            circ.cx(a[q], a[pa])


# ---------------------------------------------------------------------------
# 2. Exact 120-Toffoli / 43-Qubit GF(2^12) Reversible Inverter
# ---------------------------------------------------------------------------

def build_120t_43q_gf12_tower_inverter(basis: str = "tower34") -> KickmixLiteCircuit:
    c3 = find_irred_quad_over_gf8()
    c6 = find_irred_quad_over_gf64(c3)
    c_irred_34, _, _ = find_irred_quartic_over_gf8()
    cnot_34_to_q, cnot_q_to_34, cnot_std_to_q, cnot_q_to_std = find_isomorphism_to_std_and_tower34(c3, c6, c_irred_34)
    terms15 = precompute_15t_gf64_bilinear_f82(c3)

    circ = KickmixLiteCircuit(num_qubits=43)
    a = list(range(0, 12))
    out = list(range(12, 24))
    n1 = list(range(24, 30))
    n1_inv = list(range(30, 36))
    n2 = list(range(36, 39))
    n2_inv = list(range(39, 42))
    anc = 42

    a0, a1 = a[:6], a[6:]
    out0, out1 = out[:6], out[6:]

    # Basis change input `a` into quad basis (0 T)
    if basis == "tower34":
        emit_cnot_ops(circ, a, cnot_34_to_q)
        emit_cnot_ops(circ, out, cnot_34_to_q)
    elif basis == "std":
        emit_cnot_ops(circ, a, cnot_std_to_q)
        emit_cnot_ops(circ, out, cnot_std_to_q)

    # Precompute 0-T linear matrices for a0^2 and c6*a1^2 in GF(64)
    sq_cols = [gf64_sq(1 << b, c3) for b in range(6)]
    c6_sq_cols = [gf64_mul(c6, gf64_sq(1 << b, c3), c3) for b in range(6)]

    def toggle_n1():
        # n1 ^= a0^2 ^ c6*a1^2 ^ a0*a1  -> ONLY 15 Toffolis!!
        emit_linear_xor(circ, a0, n1, sq_cols)
        emit_linear_xor(circ, a1, n1, c6_sq_cols)
        emit_gf64_mul_15t(circ, a0, a1, n1, anc, terms15)

    # 1. Compute N1 in GF(64) (15 T)
    toggle_n1()
    # 2. Invert N1 -> n1_inv in GF(64) (30 T via 3T GF(8) ANF!)
    emit_gf64_inv_36t(circ, n1, n1_inv, n2, n2_inv, anc, c3)
    # 3. out0 ^= (a0 ^ a1) * n1_inv (15 T) and out1 ^= a1 * n1_inv (15 T) -> 30 T total!
    for i in range(6):
        circ.cx(a1[i], a0[i])  # a0 temporarily holds a0 ^ a1
    emit_gf64_mul_15t(circ, a0, n1_inv, out0, anc, terms15)
    for i in range(6):
        circ.cx(a1[i], a0[i])  # restore a0
    emit_gf64_mul_15t(circ, a1, n1_inv, out1, anc, terms15)
    # 4. Uncompute n1_inv (30 T) + n1 (15 T) -> 45 T!
    emit_gf64_inv_36t(circ, n1, n1_inv, n2, n2_inv, anc, c3)
    toggle_n1()

    # Restore basis (0 T)
    if basis == "tower34":
        emit_cnot_ops(circ, out, cnot_q_to_34)
        emit_cnot_ops(circ, a, cnot_q_to_34)
    elif basis == "std":
        emit_cnot_ops(circ, out, cnot_q_to_std)
        emit_cnot_ops(circ, a, cnot_q_to_std)

    return circ


def main() -> None:
    t0 = time.perf_counter()
    c_irred_34, _, _ = find_irred_quartic_over_gf8()
    circ = build_120t_43q_gf12_tower_inverter(basis="tower34")
    zpow = sum(1 for op in circ.ops if op[0] == "Z_POW")
    print(f"[NEW RECORD GF12 INV] Q={circ.num_qubits}, T={circ.toffolis} (was 132T / 378T!), Z_POW={zpow}, ops={len(circ.ops)}")
    assert circ.num_qubits == 43 and circ.toffolis == 120 and zpow == 0

    # EXHAUSTIVE 4,096 / 4,096 verification (every element of GF(2^12), with random non-zero initial out!)
    rng = np.random.default_rng(20261207)
    a_all = np.arange(4096, dtype=np.uint64)
    o_init = rng.integers(0, 4096, size=4096, dtype=np.uint64)
    init_st = np.zeros((43, 4096), dtype=np.uint8)
    for b in range(12):
        init_st[b] = (a_all >> b) & 1
        init_st[12 + b] = (o_init >> b) & 1

    fin_st, hmr_ok = sim_verify_circuit(circ, init_st)
    got_a = sum(fin_st[b].astype(np.uint64) << b for b in range(12))
    got_o = sum(fin_st[12 + b].astype(np.uint64) << b for b in range(12))
    exp_o = np.array([int(oi) ^ tower34_inv(int(av), c_irred_34) for oi, av in zip(o_init, a_all)], dtype=np.uint64)
    in_ok = bool(np.array_equal(got_a, a_all))
    inv_ok = bool(np.array_equal(got_o, exp_o))
    anc_ok = bool(np.all(fin_st[24:] == 0)) and hmr_ok
    print(f"[EXHAUSTIVE 4,096/4,096 VERIFY ({time.perf_counter() - t0:.2f}s)] in_ok={in_ok} inv_ok={inv_ok} anc_ok={anc_ok}")
    assert in_ok and inv_ok and anc_ok

    base_dir = os.path.dirname(os.path.abspath(__file__))
    kmx_path = os.path.join(base_dir, "gf12_inv_120t_43q.kmx")
    export_kmx(circ, {"a": list(range(12)), "out": list(range(12, 24))}, kmx_path, forbid_zpow=True)
    hal_bin = os.path.join(base_dir, "kmb_tri_hal_verify")
    proc = subprocess.run([hal_bin, kmx_path, "12", "12", "128"], capture_output=True, text=True)
    print(f"[GATE 0] Tri-HAL Verify (exit={proc.returncode}): {proc.stdout.strip()}")
    assert proc.returncode == 0


if __name__ == "__main__":
    main()
