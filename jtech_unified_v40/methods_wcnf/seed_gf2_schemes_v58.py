#!/usr/bin/env python3
"""
Exact Seed Generator for GF(2^k) Bilinear Rank Reduction (v58)
---------------------------------------------------------------
1. Generates exact R=27 Karatsuba decomposition in GF(2^8) mod 0x11B.
2. Generates exact R=42 Toom-Cook + F_{(2^3)^4} tower isomorphism
   decomposition in standard GF(2^12) mod 0x1053.
3. Verifies both seeds bit-exact before saving to iterations/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "qcc_apex"))
sys.path.insert(0, str(ROOT / "methods_wcnf"))

from gf2_bilinear_wcnf import gf2k_mul, verify_scheme_exhaustive
from dqi_gf12_42t_sota import gf8_mul, gf8_inv, find_irred_quartic_over_gf8, tower34_mul
from dqi_tower_montgomery import gf12_std_mul


def karatsuba_forms(n: int) -> list[tuple[int, int, int]]:
    if n == 1:
        return [(1, 1, 1)]
    assert n % 2 == 0
    h = n // 2
    sub = karatsuba_forms(h)
    out: list[tuple[int, int, int]] = []
    for u, v, c in sub:
        out.append((u, v, c ^ (c << h)))
    for u, v, c in sub:
        out.append((u << h, v << h, (c << (2 * h)) ^ (c << h)))
    for u, v, c in sub:
        out.append((u | (u << h), v | (v << h), c << h))
    return out


def poly_mod_gf2(val: int, poly: int, k: int) -> int:
    res = val
    for bit in range(2 * k - 2, k - 1, -1):
        if (res >> bit) & 1:
            res ^= poly << (bit - k)
    return res & ((1 << k) - 1)


def build_gf2_8_karatsuba_r27(poly: int = 0x11B) -> dict:
    forms = karatsuba_forms(8)
    u_rows = [u for u, _, _ in forms]
    v_rows = [v for _, v, _ in forms]
    w_cols = [poly_mod_gf2(c, poly, 8) for _, _, c in forms]
    rank, mism = verify_scheme_exhaustive(u_rows, v_rows, w_cols, 8, poly)
    assert rank == 27 and mism == 0, f"GF(2^8) seed check failed: rank={rank}, mism={mism}"
    return {
        "k": 8,
        "poly": f"0x{poly:x}",
        "rank": rank,
        "source": "3-level Karatsuba mod 0x11B",
        "u_rows": u_rows,
        "v_rows": v_rows,
        "w_cols": w_cols,
    }


def _gf2_invert_12(rows: list[int]) -> list[int]:
    aug = [rows[r] | (1 << (12 + r)) for r in range(12)]
    for col in range(12):
        piv = next(r for r in range(col, 12) if (aug[r] >> col) & 1)
        aug[col], aug[piv] = aug[piv], aug[col]
        for r in range(12):
            if r != col and ((aug[r] >> col) & 1):
                aug[r] ^= aug[col]
    return [(aug[r] >> 12) & 0xFFF for r in range(12)]


def _transpose_12(rows: list[int]) -> list[int]:
    out = [0] * 12
    for r in range(12):
        for c in range(12):
            if (rows[r] >> c) & 1:
                out[c] |= 1 << r
    return out


def _apply_rows_12(vec: int, rows: list[int]) -> int:
    out = 0
    for r in range(12):
        if (vec & rows[r]).bit_count() & 1:
            out |= 1 << r
    return out


def build_gf2_12_toom_r42(poly: int = 0x1053) -> dict:
    c_irred, mu, gamma = find_irred_quartic_over_gf8()
    m_pows = [1, mu, gf12_std_mul(mu, mu)]
    g_pows = [1, gamma, gf12_std_mul(gamma, gamma)]
    g_pows.append(gf12_std_mul(g_pows[2], gamma))
    basis_std = [gf12_std_mul(m_pows[i], g_pows[k]) for k in range(4) for i in range(3)]
    T_t2s = [sum(((basis_std[c] >> r) & 1) << c for c in range(12)) for r in range(12)]
    T_s2t = _gf2_invert_12(T_t2s)
    T_s2t_T = _transpose_12(T_s2t)

    # Toom-Cook M_out over GF(8), matching dqi_gf12_42t_sota.py
    fin_pts = [1, 2, 3, 4, 5]
    V = [[0] * 5 for _ in range(5)]
    for r, z in enumerate(fin_pts):
        zp = z
        for c in range(5):
            V[r][c] = zp
            zp = gf8_mul(zp, z)
    aug = [V[r] + [1 if r == c else 0 for c in range(5)] for r in range(5)]
    for col in range(5):
        piv = next(r for r in range(col, 5) if aug[r][col] != 0)
        aug[col], aug[piv] = aug[piv], aug[col]
        inv_p = gf8_inv(aug[col][col])
        aug[col] = [gf8_mul(x, inv_p) for x in aug[col]]
        for r in range(5):
            if r != col and aug[r][col] != 0:
                fac = aug[r][col]
                aug[r] = [aug[r][c] ^ gf8_mul(fac, aug[col][c]) for c in range(10)]
    V_inv = [aug[r][5:] for r in range(5)]

    pw = [[0] * 7 for _ in range(7)]
    pw[0][0] = 1
    pw[6][6] = 1
    for k in range(1, 6):
        for j, z in enumerate(fin_pts):
            w_jk = V_inv[k - 1][j]
            z6 = gf8_mul(gf8_mul(z, z), gf8_mul(gf8_mul(z, z), gf8_mul(z, z)))
            pw[k][j + 1] ^= w_jk
            pw[k][0] ^= w_jk
            pw[k][6] ^= gf8_mul(w_jk, z6)

    M_out = [[0] * 7 for _ in range(4)]
    for e_i in range(7):
        M_out[0][e_i] = pw[0][e_i] ^ gf8_mul(c_irred, pw[4][e_i])
        M_out[1][e_i] = pw[1][e_i] ^ pw[4][e_i] ^ gf8_mul(c_irred, pw[5][e_i])
        M_out[2][e_i] = pw[2][e_i] ^ pw[5][e_i] ^ gf8_mul(c_irred, pw[6][e_i])
        M_out[3][e_i] = pw[3][e_i] ^ pw[6][e_i]

    # 6 Karatsuba bilinear forms in GF(2^3) mod (u^3 + u + 1)
    gf8_forms = [
        (0b001, 0b001, 0b111),  # m0 = x0 * y0
        (0b010, 0b010, 0b101),  # m1 = x1 * y1
        (0b100, 0b100, 0b001),  # m2 = x2 * y2
        (0b011, 0b011, 0b010),  # m3 = (x0^x1)*(y0^y1)
        (0b101, 0b101, 0b100),  # m4 = (x0^x2)*(y0^y2)
        (0b110, 0b110, 0b011),  # m5 = (x1^x2)*(y1^y2)
    ]

    u_rows, v_rows, w_cols = [], [], []
    eval_pts = [0, 1, 2, 3, 4, 5, None]
    for e_i, z in enumerate(eval_pts):
        if z == 0:
            coeffs = [1, 0, 0, 0]
        elif z is None:
            coeffs = [0, 0, 0, 1]
        else:
            z2 = gf8_mul(z, z)
            z3 = gf8_mul(z2, z)
            coeffs = [1, z, z2, z3]

        # Build 3x12 linear map E_rows[ob] extracting 3-bit evaluated limb from 12-bit tower vec
        E_rows = [0, 0, 0]
        for l_idx, c in enumerate(coeffs):
            if c == 0:
                continue
            for ib in range(3):
                prod = gf8_mul(c, 1 << ib)
                for ob in range(3):
                    if (prod >> ob) & 1:
                        E_rows[ob] |= 1 << (3 * l_idx + ib)

        for x_mask, y_mask, z_mask in gf8_forms:
            ut = 0
            vt = 0
            for ob in range(3):
                if (x_mask >> ob) & 1:
                    ut ^= E_rows[ob]
                if (y_mask >> ob) & 1:
                    vt ^= E_rows[ob]
            # Map output GF(8) element z_mask through M_out[:, e_i] into 12-bit tower vec
            wt = 0
            for l_idx in range(4):
                wt |= gf8_mul(M_out[l_idx][e_i], z_mask) << (3 * l_idx)

            u_rows.append(_apply_rows_12(ut, T_s2t_T))
            v_rows.append(_apply_rows_12(vt, T_s2t_T))
            w_cols.append(_apply_rows_12(wt, T_t2s))

    # Verify all 12x12 basis pairs + 50,000 random pairs mod 0x1053
    for i in range(12):
        for j in range(12):
            a = 1 << i
            b = 1 << j
            got = 0
            for r in range(42):
                if ((u_rows[r] >> i) & 1) and ((v_rows[r] >> j) & 1):
                    got ^= w_cols[r]
            exp = gf2k_mul(a, b, 12, poly)
            assert got == exp, f"Basis mismatch ({i},{j}): got=0x{got:x} exp=0x{exp:x}"

    rng = np.random.default_rng(5812)
    for a, b in rng.integers(0, 4096, size=(50000, 2)):
        aa, bb = int(a), int(b)
        got = 0
        for r in range(42):
            if ((u_rows[r] & aa).bit_count() & 1) and ((v_rows[r] & bb).bit_count() & 1):
                got ^= w_cols[r]
        exp = gf2k_mul(aa, bb, 12, poly)
        assert got == exp

    return {
        "k": 12,
        "poly": f"0x{poly:x}",
        "rank": 42,
        "source": f"Toom-Cook F_(2^3)^4 (w^4+w+{c_irred}) isomorphism to poly 0x{poly:x}",
        "u_rows": u_rows,
        "v_rows": v_rows,
        "w_cols": w_cols,
    }


def main() -> None:
    it_dir = ROOT / "iterations"
    it_dir.mkdir(parents=True, exist_ok=True)
    s8 = build_gf2_8_karatsuba_r27(0x11B)
    p8 = it_dir / "v58_seed_gf2_8_r27.json"
    p8.write_text(json.dumps(s8, indent=2), encoding="utf-8")
    print(f"[SEED GF(2^8)]  rank={s8['rank']} (65,536/65,536 verified) -> {p8}")

    s12 = build_gf2_12_toom_r42(0x1053)
    p12 = it_dir / "v58_seed_gf2_12_r42.json"
    p12.write_text(json.dumps(s12, indent=2), encoding="utf-8")
    print(f"[SEED GF(2^12)] rank={s12['rank']} (144/144 basis + 50,000 random verified) -> {p12}")


if __name__ == "__main__":
    main()
