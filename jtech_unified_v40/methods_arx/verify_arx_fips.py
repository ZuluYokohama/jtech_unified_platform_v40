#!/usr/bin/env python3
"""
Pure-Python FIPS 180-4 forward verification harness for v43 coupled ARX candidates.
Recomputes the genuine SHA-256 message schedule W[0..R-1] purely from W[0..15] (never
allowing uncoupled W[16..R-1] overrides), enforces distinct blocks (m_a != m_b), computes
explicit IV Hamming delta (hw_dIV) and Davies-Meyer feed-forward delta (hw_dm_out), and
fails hard if any entry claims "sfs" when is_true_sfs (hw_dIV == 0 and hw_dm_out == 0) is False.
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

    bwd_match_verified = 0
    true_sfs_verified = 0
    for c in candidates:
        mode = c["mode"]
        src = c["source"]
        rounds = int(c["rounds"])
        iv_a = parse_u32_list(c["s0_a"])
        iv_b = parse_u32_list(c["s0_b"])
        iv_delta = parse_u32_list(c["iv_delta"])
        m_a = parse_u32_list(c["m_a"])
        m_b = parse_u32_list(c["m_b"])
        exp_a = parse_u32_list(c["s_out_a"])
        exp_b = parse_u32_list(c["s_out_b"])

        hw_dw16 = hw_diff(m_a, m_b)
        assert hw_dw16 >= 1, f"{mode}: requires distinct 16-word blocks (hw_diff(m_a, m_b) >= 1)"
        assert hw_dw16 == int(c["hw_dw16"]), f"{mode}: hw_dw16 mismatch ({hw_dw16} != {c['hw_dw16']})"

        hw_dIV = hw_diff(iv_a, iv_b)
        assert [(a ^ b) & MASK32 for a, b in zip(iv_a, iv_b)] == iv_delta, f"{mode}: iv_delta mismatch"
        assert hw_dIV == int(c["hw_iv_delta"]), f"{mode}: hw_iv_delta mismatch ({hw_dIV})"

        wa = expand_schedule(m_a, rounds)
        wb = expand_schedule(m_b, rounds)
        sched_hw = hw_diff(wa[16:rounds], wb[16:rounds])
        assert sched_hw == int(c["hw_dw_sched"]), f"{mode}: coupled schedule hw mismatch ({sched_hw})"

        s16_a, out_a = compress_rounds(iv_a, wa, rounds)
        s16_b, out_b = compress_rounds(iv_b, wb, rounds)
        assert out_a == exp_a and out_b == exp_b, f"{mode}: forward round state mismatch"

        hw_out = hw_diff(out_a, out_b)
        assert hw_out == int(c["hw_ds_out"]), f"{mode}: hw_ds_out mismatch ({hw_out})"

        dm_a = [(iv + se) & MASK32 for iv, se in zip(iv_a, out_a)]
        dm_b = [(iv + se) & MASK32 for iv, se in zip(iv_b, out_b)]
        hw_dm_out = hw_diff(dm_a, dm_b)
        is_true_sfs = (hw_dIV == 0 and hw_dm_out == 0)

        classification = str(c.get("classification", ""))
        claims_sfs = (
            "sfs" in mode.lower()
            or "semi_free_start" in mode.lower()
            or "semi-free-start" in mode.lower()
            or "sfs" in classification.lower()
            or bool(c.get("is_true_sfs", False))
        )
        assert not (claims_sfs and not is_true_sfs), (
            f"{mode}: FALSE SFS CLAIM (hw_dIV={hw_dIV}, hw_dm_out={hw_dm_out}, is_true_sfs={is_true_sfs})"
        )

        if "dm_out_a" in c:
            assert parse_u32_list(c["dm_out_a"]) == dm_a, f"{mode}: dm_out_a mismatch"
        if "dm_out_b" in c:
            assert parse_u32_list(c["dm_out_b"]) == dm_b, f"{mode}: dm_out_b mismatch"
        if "hw_dm_out" in c:
            assert int(c["hw_dm_out"]) == hw_dm_out, f"{mode}: hw_dm_out mismatch ({hw_dm_out})"
        if "is_true_sfs" in c:
            assert bool(c["is_true_sfs"]) is is_true_sfs, f"{mode}: is_true_sfs mismatch ({is_true_sfs})"

        if "coupled_bwd_state_match" in mode or "bwd_inv_state_collision" in mode:
            assert hw_out == 0, f"{mode}: backward state match failed forward check (hw_out={hw_out})"
            bwd_match_verified += 1
        elif claims_sfs:
            true_sfs_verified += 1
        else:
            assert iv_a == IV8 and iv_b == IV8 and hw_dIV == 0, f"{mode}: Mode A must use fixed FIPS 180-4 IV"

        print(
            f"[PASS] {mode} ({src}, R={rounds}): "
            f"hw_dIV={hw_dIV} hw(dW0..15)={hw_dw16} "
            f"hw(dW16..{rounds-1})={sched_hw} hw(dS16)={hw_diff(s16_a, s16_b)} "
            f"hw(dS{rounds})={hw_out} hw_dm_out={hw_dm_out} is_true_sfs={is_true_sfs}"
        )

    assert bwd_match_verified >= 4, (
        f"Expected >= 4 verified coupled_bwd_state_match entries (CPU + GPU for R25 & R32), got {bwd_match_verified}"
    )
    print(
        f"[ALL PASS] Verified {len(candidates)} coupled FIPS 180-4 candidates "
        f"(true_sfs={true_sfs_verified}, coupled_bwd_state_match={bwd_match_verified})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
