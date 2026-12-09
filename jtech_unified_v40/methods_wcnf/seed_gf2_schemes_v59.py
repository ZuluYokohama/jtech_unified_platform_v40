#!/usr/bin/env python3
"""
Exact Algebraic Winograd/CRT Seed Generator for GF(2^8) and GF(2^12) (v59)
--------------------------------------------------------------------------
1. Generates exact algebraic R=24 decomposition in GF(2^8) mod 0x11B via F_{(2^2)^4}
   Winograd/CRT (65,536/65,536 exhaustive verification) -> iterations/v59_seed_gf2_8_r24.json.
2. Generates a distinct algebraic R=42 decomposition in GF(2^12) mod 0x1053 via F_{(2^2)^6}
   Winograd/CRT (144/144 basis + 100,000 random verification) -> iterations/v59_seed_gf2_12_f4tower_r42.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "methods_wcnf"))

from gf2_bilinear_wcnf import gf2k_mul, verify_scheme_exhaustive

# Standard F_4 multiplication & inverse over 2-bit elements {0, 1, 2=w, 3=w^2=w+1}
F4_MUL = (
    (0, 0, 0, 0),
    (0, 1, 2, 3),
    (0, 2, 3, 1),
    (0, 3, 1, 2),
)
F4_INV = (0, 1, 3, 2)
# Exact 3-term F_2 Karatsuba bilinear triples for F_4 multiplication:
# (a0 + a1*w)(b0 + b1*w) = (p0 ^ p1) + (p1 ^ p2)*w, where
# p0 = a0*b0 (mask 1,1 -> out 3), p1 = a1*b1 (mask 2,2 -> out 1), p2 = (a0^a1)*(b0^b1) (mask 3,3 -> out 2)
# Check: a=w(2), b=w(2) => p1=1 -> out 1 (ok w^2=w+1? Wait: w^2 = 1 + w = 3!! Check:
#   F4_KAR checks for a=2(10_2), b=2(10_2): p1=1 -> out 01(1), p2=1 -> out 10(2) => 1^2 = 3! EXACT!)
F4_KAR = ((1, 1, 3), (2, 2, 1), (3, 3, 2))


def _f4_pmul(A: list[int], B: list[int]) -> list[int]:
    C = [0] * (len(A) + len(B) - 1)
    for i, a in enumerate(A):
        for j, b in enumerate(B):
            C[i + j] ^= F4_MUL[a][b]
    while len(C) > 1 and C[-1] == 0:
        C.pop()
    return C


def _f4_padd(A: list[int], B: list[int]) -> list[int]:
    n = max(len(A), len(B))
    C = [(A[i] if i < len(A) else 0) ^ (B[i] if i < len(B) else 0) for i in range(n)]
    while len(C) > 1 and C[-1] == 0:
        C.pop()
    return C


def _f4_pdivmod(A: list[int], B: list[int]) -> tuple[list[int], list[int]]:
    A = list(A)
    while len(A) > 1 and A[-1] == 0:
        A.pop()
    db = len(B) - 1
    inv_lc = F4_INV[B[-1]]
    Q = [0] * max(1, len(A) - db)
    while len(A) - 1 >= db and not (len(A) == 1 and A[0] == 0):
        sh = len(A) - 1 - db
        coef = F4_MUL[A[-1]][inv_lc]
        Q[sh] ^= coef
        for i in range(db + 1):
            A[sh + i] ^= F4_MUL[coef][B[i]]
        while len(A) > 1 and A[-1] == 0:
            A.pop()
    return Q, A


def _f4_pxgcd(A: list[int], B: list[int]) -> tuple[list[int], list[int], list[int]]:
    u0, u1 = [1], [0]
    v0, v1 = [0], [1]
    while not (len(B) == 1 and B[0] == 0):
        q, r = _f4_pdivmod(A, B)
        A, B = B, r
        u0, u1 = u1, _f4_padd(u0, _f4_pmul(q, u1))
        v0, v1 = v1, _f4_padd(v0, _f4_pmul(q, v1))
    inv_a = F4_INV[A[0]]
    return [1], [F4_MUL[c][inv_a] for c in u0], [F4_MUL[c][inv_a] for c in v0]


def _f2_rank(vecs: list[int], k: int) -> int:
    M = list(vecs)
    r = 0
    for b in range(k):
        piv = -1
        for i in range(r, len(M)):
            if (M[i] >> b) & 1:
                piv = i
                break
        if piv < 0:
            continue
        M[r], M[piv] = M[piv], M[r]
        for i in range(len(M)):
            if i != r and ((M[i] >> b) & 1):
                M[i] ^= M[r]
        r += 1
    return r


def _f2_inv_cols(cols: list[int], k: int) -> list[int]:
    A = [
        [(cols[j] >> i) & 1 for j in range(k)] + [1 if i == j else 0 for j in range(k)]
        for i in range(k)
    ]
    for col in range(k):
        piv = next(r for r in range(col, k) if A[r][col])
        A[col], A[piv] = A[piv], A[col]
        for r in range(k):
            if r != col and A[r][col]:
                for c in range(2 * k):
                    A[r][c] ^= A[col][c]
    return [sum(A[i][k + j] << i for i in range(k)) for j in range(k)]


def _mat_vec(M_cols: list[int], v: int, k: int) -> int:
    out = 0
    for j in range(k):
        if (v >> j) & 1:
            out ^= M_cols[j]
    return out


def _find_f4_tower_basis(k: int, poly: int) -> tuple[int, int, list[int], list[int]]:
    assert k % 2 == 0
    d = k // 2
    w = next(x for x in range(2, 1 << k) if (gf2k_mul(x, x, k, poly) ^ x ^ 1) == 0)
    y_elem = None
    basis_out = None
    for y in range(2, 1 << k):
        if y in (w, w ^ 1):
            continue
        pows = [1]
        for _ in range(d - 1):
            pows.append(gf2k_mul(pows[-1], y, k, poly))
        basis = []
        for yp in pows:
            basis.append(yp)
            basis.append(gf2k_mul(w, yp, k, poly))
        if _f2_rank(basis, k) == k:
            y_elem = y
            basis_out = basis
            break
    assert y_elem is not None and basis_out is not None
    B_inv = _f2_inv_cols(basis_out, k)
    return w, y_elem, basis_out, B_inv


def _find_irred_quads_over_f4() -> list[list[int]]:
    irreds = []
    for c0 in (1, 2, 3):
        for c1 in range(4):
            P = [c0, c1, 1]
            has_root = False
            for pt in range(4):
                val = c0 ^ F4_MUL[c1][pt] ^ F4_MUL[pt][pt]
                if val == 0:
                    has_root = True
                    break
            if not has_root:
                irreds.append(P)
    return irreds


def build_f4_crt_scheme(k: int, poly: int, n_quad_moduli: int) -> tuple[list[int], list[int], list[int], str]:
    d = k // 2
    w, y_elem, _, B_inv = _find_f4_tower_basis(k, poly)
    irreds = _find_irred_quads_over_f4()
    assert len(irreds) >= n_quad_moduli
    quad_mods = irreds[:n_quad_moduli]
    lin_mods = [[pt, 1] for pt in range(4)]  # y + pt (for pt=0,1,w,w^2 -> y, y+1, y+w, y+w^2)
    moduli = lin_mods + quad_mods

    M_tot = [1]
    for m in moduli:
        M_tot = _f4_pmul(M_tot, m)
    assert len(M_tot) == 2 * d - 1 and M_tot[-1] == 1, f"Unexpected M_tot deg {len(M_tot)-1} for d={d}"

    E_polys = []
    for m in moduli:
        M_other, _ = _f4_pdivmod(M_tot, m)
        g, u, _ = _f4_pxgcd(M_other, m)
        assert g == [1]
        _, u_mod = _f4_pdivmod(u, m)
        _, E_i = _f4_pdivmod(_f4_pmul(M_other, u_mod), M_tot)
        E_polys.append(E_i)

    y_pows = [1]
    for _ in range(2 * d - 2):
        y_pows.append(gf2k_mul(y_pows[-1], y_elem, k, poly))

    def f4_poly_to_gf(P: list[int]) -> int:
        acc = 0
        for idx_p, c in enumerate(P):
            if c & 1:
                acc ^= y_pows[idx_p]
            if c & 2:
                acc ^= gf2k_mul(w, y_pows[idx_p], k, poly)
        return acc

    f4_muls = []

    # 1. 4 finite points {0, 1, w, w^2}
    for idx_pt, pt in enumerate((0, 1, 2, 3)):
        def make_eval(p: int):
            def ev(A: list[int]) -> int:
                v = 0
                pw = 1
                for c in A:
                    v ^= F4_MUL[c][pw]
                    pw = F4_MUL[pw][p]
                return v
            return ev
        f4_muls.append((make_eval(pt), make_eval(pt), E_polys[idx_pt]))

    # 2. Point at infinity: leading coefficient a_{d-1} * b_{d-1} * M_tot(y)
    f4_muls.append((lambda A: A[d - 1], lambda B: B[d - 1], M_tot))

    # 3. Irreducible quadratic moduli y^2 + c1*y + c0: Karatsuba (3 muls in F_4)
    for idx_q, P2 in enumerate(quad_mods):
        c0, c1, _ = P2
        E_q = E_polys[4 + idx_q]
        # (A0 + A1*y)(B0 + B1*y) = q0*(1+y) + q1*(y + y^2) + q2*y
        # mod (y^2 = c1*y + c0): y + y^2 = (1^c1)*y + c0 = [c0, 1^c1]
        _, out_q0 = _f4_pdivmod(_f4_pmul(E_q, [1, 1]), M_tot)
        _, out_q1 = _f4_pdivmod(_f4_pmul(E_q, [c0, 1 ^ c1]), M_tot)
        _, out_q2 = _f4_pdivmod(_f4_pmul(E_q, [0, 1]), M_tot)

        def make_mod_q(modP: list[int], sel: int):
            def fn(A: list[int]) -> int:
                _, r = _f4_pdivmod(A, modP)
                a0 = r[0] if len(r) > 0 else 0
                a1 = r[1] if len(r) > 1 else 0
                if sel == 0:
                    return a0
                if sel == 1:
                    return a1
                return a0 ^ a1
            return fn

        f4_muls.append((make_mod_q(P2, 0), make_mod_q(P2, 0), out_q0))
        f4_muls.append((make_mod_q(P2, 1), make_mod_q(P2, 1), out_q1))
        f4_muls.append((make_mod_q(P2, 2), make_mod_q(P2, 2), out_q2))

    U, V, W = [], [], []
    for fnA, fnB, outP in f4_muls:
        a_bits = [0, 0]
        b_bits = [0, 0]
        for bit in range(k):
            pc = _mat_vec(B_inv, 1 << bit, k)
            poly_f4 = [(pc >> (2 * idx_c)) & 3 for idx_c in range(d)]
            va = fnA(poly_f4)
            vb = fnB(poly_f4)
            if va & 1:
                a_bits[0] |= 1 << bit
            if va & 2:
                a_bits[1] |= 1 << bit
            if vb & 1:
                b_bits[0] |= 1 << bit
            if vb & 2:
                b_bits[1] |= 1 << bit
        out1 = f4_poly_to_gf(outP)
        outw = f4_poly_to_gf([F4_MUL[c][2] for c in outP])
        for ua, ub, uc in F4_KAR:
            U.append((a_bits[0] if (ua & 1) else 0) ^ (a_bits[1] if (ua & 2) else 0))
            V.append((b_bits[0] if (ub & 1) else 0) ^ (b_bits[1] if (ub & 2) else 0))
            W.append((out1 if (uc & 1) else 0) ^ (outw if (uc & 2) else 0))

    desc = f"Algebraic F_((2^2)^{d}) Winograd/CRT ({4 + 1} lin/inf + {n_quad_moduli} deg-2 over F_4) mod 0x{poly:x}"
    return U, V, W, desc


def build_gf2_8_r24(poly: int = 0x11B) -> dict:
    u, v, w, desc = build_f4_crt_scheme(8, poly, n_quad_moduli=1)
    rank, mism = verify_scheme_exhaustive(u, v, w, 8, poly)
    assert rank == 24 and mism == 0, f"GF(2^8) R=24 verification failed: rank={rank}, mism={mism}"
    return {
        "k": 8,
        "poly": f"0x{poly:x}",
        "rank": rank,
        "source": desc,
        "u_rows": u,
        "v_rows": v,
        "w_cols": w,
    }


def build_gf2_12_f4tower_r42(poly: int = 0x1053) -> dict:
    u, v, w, desc = build_f4_crt_scheme(12, poly, n_quad_moduli=3)
    assert len(u) == 42
    for i in range(12):
        for j in range(12):
            a = 1 << i
            b = 1 << j
            got = 0
            for r in range(42):
                if ((u[r] >> i) & 1) and ((v[r] >> j) & 1):
                    got ^= w[r]
            exp = gf2k_mul(a, b, 12, poly)
            assert got == exp, f"Basis mismatch ({i},{j}): got=0x{got:x} exp=0x{exp:x}"
    rng = np.random.default_rng(5912)
    for a, b in rng.integers(0, 4096, size=(100000, 2)):
        aa, bb = int(a), int(b)
        got = 0
        for r in range(42):
            if ((u[r] & aa).bit_count() & 1) and ((v[r] & bb).bit_count() & 1):
                got ^= w[r]
        exp = gf2k_mul(aa, bb, 12, poly)
        assert got == exp
    return {
        "k": 12,
        "poly": f"0x{poly:x}",
        "rank": 42,
        "source": desc,
        "u_rows": u,
        "v_rows": v,
        "w_cols": w,
    }


def main() -> None:
    it_dir = ROOT / "iterations"
    it_dir.mkdir(parents=True, exist_ok=True)

    s8 = build_gf2_8_r24(0x11B)
    p8 = it_dir / "v59_seed_gf2_8_r24.json"
    p8.write_text(json.dumps(s8, indent=2), encoding="utf-8")
    print(f"[SEED GF(2^8)  v59] rank={s8['rank']} (65,536/65,536 verified) -> {p8}")

    s12 = build_gf2_12_f4tower_r42(0x1053)
    p12 = it_dir / "v59_seed_gf2_12_f4tower_r42.json"
    p12.write_text(json.dumps(s12, indent=2), encoding="utf-8")
    print(f"[SEED GF(2^12) v59] rank={s12['rank']} (144/144 basis + 100,000 random verified) -> {p12}")


if __name__ == "__main__":
    main()
