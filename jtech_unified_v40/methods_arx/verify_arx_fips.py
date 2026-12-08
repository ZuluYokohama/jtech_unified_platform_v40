#!/usr/bin/env python3
"""
Pure-Python FIPS 180-4 forward verification harness for v43 SFS & coupled ARX candidates.
Recomputes the genuine SHA-256 message schedule W[0..R-1] purely from W[0..15] (never
allowing uncoupled W[16..R-1] overrides) and verifies S_0 ^ S'_0, middle S_16, and S_R.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

MASK32 = 0xFFFFFFFF


def _is_prime(n: int) -> bool:
    return n >= 2 and all(n % d != 0 for d in range(2, int(n**0.5) + 1))


def _sha256_constants() -> tuple[list[int], list[int]]:
    primes: list[int] = []
    p = 2
    while len(primes) < 64:
        if _is_prime(p):
            primes.append(p)
        p += 1
    k64 = [int(math.modf(pr ** (1.0 / 3.0))[0] * (1 << 32)) & MASK32 for pr in primes]
    iv8 = [int(math.modf(pr ** 0.5)[0] * (1 << 32)) & MASK32 for pr in primes[:8]]
    return k64, iv8


K64, IV8 = _sha256_constants()


def rotr(x: int, n: int) -> int:
    return ((x >> n) | (x << (32 - n))) & MASK32


def expand_schedule(m16: list[int], rounds: int) -> list[int]:
    w = [x & MASK32 for x in m16]
    assert len(w) == 16
    for i in range(16, rounds):
        s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10)
        s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3)
        w.append((s1 + w[i - 7] + s0 + w[i - 16]) & MASK32)
    return w


def step_fwd(s: list[int], w_i: int, r: int) -> list[int]:
    a, b, c, d, e, f, g, h = s
    sig1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)
    ch = (e & f) ^ ((~e & MASK32) & g)
    t1 = (h + sig1 + ch + K64[r] + w_i) & MASK32
    sig0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)
    maj = (a & b) ^ (a & c) ^ (b & c)
    t2 = (sig0 + maj) & MASK32
    return [(t1 + t2) & MASK32, a, b, c, (d + t1) & MASK32, e, f, g]


def compress_rounds(iv: list[int], w: list[int], rounds: int) -> tuple[list[int], list[int]]:
    s = [x & MASK32 for x in iv]
    s16 = s[:]
    for r in range(rounds):
        if r == 16:
            s16 = s[:]
        s = step_fwd(s, w[r], r)
    return s16, s


def hw_diff(a: list[int], b: list[int]) -> int:
    return sum(((x ^ y) & MASK32).bit_count() for x, y in zip(a, b))


def parse_u32_list(vals: list[str]) -> list[int]:
    return [int(v, 16) if isinstance(v, str) else int(v) for v in vals]


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    cand_path = Path(sys.argv[1]) if len(sys.argv) > 1 else (root / "build" / "v43_sfs_candidates.json")
    data = json.loads(cand_path.read_text(encoding="utf-8"))
    candidates = data.get("candidates", [])
    assert candidates, f"No candidates found in {cand_path}"

    sfs_verified = 0
    for c in candidates:
        mode = c["mode"]
        src = c["source"]
        rounds = int(c["rounds"])
        s0_a = parse_u32_list(c["s0_a"])
        s0_b = parse_u32_list(c["s0_b"])
        iv_delta = parse_u32_list(c["iv_delta"])
        m_a = parse_u32_list(c["m_a"])
        m_b = parse_u32_list(c["m_b"])
        exp_a = parse_u32_list(c["s_out_a"])
        exp_b = parse_u32_list(c["s_out_b"])

        assert [(a ^ b) & MASK32 for a, b in zip(s0_a, s0_b)] == iv_delta, f"{mode}: iv_delta mismatch"
        assert hw_diff(s0_a, s0_b) == int(c["hw_iv_delta"]), f"{mode}: hw_iv_delta mismatch"

        wa = expand_schedule(m_a, rounds)
        wb = expand_schedule(m_b, rounds)
        sched_hw = hw_diff(wa[16:rounds], wb[16:rounds])
        assert sched_hw == int(c["hw_dw_sched"]), f"{mode}: coupled schedule hw mismatch ({sched_hw})"

        s16_a, out_a = compress_rounds(s0_a, wa, rounds)
        s16_b, out_b = compress_rounds(s0_b, wb, rounds)
        assert out_a == exp_a and out_b == exp_b, f"{mode}: forward round state mismatch"

        hw_out = hw_diff(out_a, out_b)
        assert hw_out == int(c["hw_ds_out"]), f"{mode}: hw_ds_out mismatch ({hw_out})"

        if "sfs" in mode:
            assert hw_out == 0, f"{mode}: SFS collision failed forward check (hw_out={hw_out})"
            sfs_verified += 1
        else:
            assert s0_a == IV8 and s0_b == IV8, f"{mode}: Mode A must use fixed FIPS 180-4 IV"
            assert hw_diff(m_a, m_b) >= 1, f"{mode}: Mode A requires M != M' (non-trivial differential)"

        print(
            f"[PASS] {mode} ({src}, R={rounds}): "
            f"hw(dIV)={c['hw_iv_delta']} hw(dW0..15)={c['hw_dw16']} "
            f"hw(dW16..{rounds-1})={sched_hw} hw(dS16)={hw_diff(s16_a, s16_b)} hw(dS{rounds})={hw_out}"
        )

    assert sfs_verified >= 4, f"Expected >= 4 verified SFS collisions (CPU + GPU for R25 & R32), got {sfs_verified}"
    print(f"[ALL PASS] Verified {len(candidates)} coupled FIPS 180-4 candidates ({sfs_verified} exact SFS collisions).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
