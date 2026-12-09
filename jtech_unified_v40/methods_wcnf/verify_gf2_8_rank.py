#!/usr/bin/env python3
"""
Independent exhaustive truth-table verifier for F_{2^8} (AES polynomial x^8+x^4+x^3+x+1 = 0x11b)
bilinear multiplication decompositions (U, V, W matrices of rank R).
Exhaustively checks all 256 x 256 = 65,536 pairs (a, b) in F_{2^8}^2.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

AES_MOD = 0x11B


def gf256_mul(a: int, b: int) -> int:
    res = 0
    aa = a & 0xFF
    bb = b & 0xFF
    for _ in range(8):
        if bb & 1:
            res ^= aa
        hi = aa & 0x80
        aa = (aa << 1) & 0xFF
        if hi:
            aa ^= 0x1B
        bb >>= 1
    return res & 0xFF


def _dot8(vec_bits: int, val: int) -> int:
    return (vec_bits & val & 0xFF).bit_count() & 1


def verify_bilinear(u_rows: list[int], v_rows: list[int], w_cols: list[int]) -> tuple[int, int]:
    """
    Each row r in [0..R-1]:
      u_rows[r]: 8-bit mask on input a
      v_rows[r]: 8-bit mask on input b
      w_cols[r]: 8-bit output contribution vector in F_{2^8}
    Returns (rank, mismatch_count_over_65536).
    """
    rank = len(u_rows)
    assert len(v_rows) == rank and len(w_cols) == rank
    # Precompute 256x256 evaluation cleanly
    u_tab = [[_dot8(u_rows[r], a) for r in range(rank)] for a in range(256)]
    v_tab = [[_dot8(v_rows[r], b) for r in range(rank)] for b in range(256)]
    mismatches = 0
    for a in range(256):
        ua = u_tab[a]
        for b in range(256):
            vb = v_tab[b]
            got = 0
            for r in range(rank):
                if ua[r] & vb[r]:
                    got ^= w_cols[r]
            if got != gf256_mul(a, b):
                mismatches += 1
    return rank, mismatches


def build_textbook_rank64() -> tuple[list[int], list[int], list[int]]:
    """Construct exact rank-64 bilinear decomposition over F_{2^8} mod 0x11b."""
    u_rows, v_rows, w_cols = [], [], []
    # x^i mod 0x11b for i = 0..14
    x_pows = [1]
    for _ in range(1, 15):
        nxt = x_pows[-1] << 1
        if nxt & 0x100:
            nxt ^= AES_MOD
        x_pows.append(nxt & 0xFF)
    for i in range(8):
        for j in range(8):
            u_rows.append(1 << i)
            v_rows.append(1 << j)
            w_cols.append(x_pows[i + j])
    return u_rows, v_rows, w_cols


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true", help="Verify textbook rank-64 and negative tamper test")
    ap.add_argument("--json", type=Path, help="JSON file with keys u_rows, v_rows, w_cols (list of 8-bit ints)")
    args = ap.parse_args()

    if args.selftest:
        u, v, w = build_textbook_rank64()
        rank, err = verify_bilinear(u, v, w)
        assert err == 0 and rank == 64, f"Textbook rank-64 selftest failed: err={err}"
        w_bad = list(w)
        w_bad[0] ^= 1
        _, bad_err = verify_bilinear(u, v, w_bad)
        assert bad_err > 0, "Tamper negative test failed!"
        print(f"[PASS] verify_gf2_8_rank selftest: rank={rank} checked=65536/65536 err={err} | tamper_err={bad_err}")
        return 0

    if args.json:
        obj = json.loads(args.json.read_text(encoding="utf-8"))
        rank, err = verify_bilinear(obj["u_rows"], obj["v_rows"], obj["w_cols"])
        print(f"[GF2_8_VERIFY] rank={rank} checked=65536/65536 mismatches={err}")
        return 0 if err == 0 else 2

    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
