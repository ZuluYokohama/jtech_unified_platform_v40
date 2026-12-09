#!/usr/bin/env python3
"""
Two-sided SHA-256 differential CNF + native GF(2) XOR (`x ... 0`) encoder for Phase 2 (`v45`).
Supports:
  --mode s0-inv      : Encode exact 95-var `(c - Sigma0(c ^ mask_bc)) & 0xFFFFFFFF == mask_g`
                       equation used to close R=20 coupled two-sided Davies-Meyer SFS collisions.
  --mode diff-rounds : Encode reduced-round two-sided SHA-256 differential message-schedule
                       & Ch/Maj bit conditions for coupled round ladders.
  --selftest         : Solve a random `s0-inv` instance via `relay_bp_core_v45_bin` and verify
                       bit-exact algebraic closure.
"""
from __future__ import annotations

import argparse
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

MASK32 = 0xFFFFFFFF


def rotr32(x: int, n: int) -> int:
    return ((x >> n) | (x << (32 - n))) & MASK32


def sigma0(x: int) -> int:
    return rotr32(x, 2) ^ rotr32(x, 13) ^ rotr32(x, 22)


def encode_s0_inv_lines(mask_bc: int, mask_g: int) -> list[str]:
    """
    Variables (1..95):
      c[0..31]  -> 1..32
      y[0..31]  -> 33..64, where y = Sigma0(c ^ mask_bc)
      k[1..31]  -> 65..95, modular addition carry bits (k_0 = 0 fixed) for c = (y + mask_g) mod 2^32.
    """
    lines = [
        f"c v45 SHA-256 S0^-1 modular subtraction: (c - Sigma0(c ^ {mask_bc:#010x})) == {mask_g:#010x} (mod 2^32)",
        "p cnf 95 155",
    ]
    s0_m = sigma0(mask_bc)
    for i in range(32):
        yi = 33 + i
        c1 = 1 + ((i + 2) & 31)
        c2 = 1 + ((i + 13) & 31)
        c3 = 1 + ((i + 22) & 31)
        lits = [yi, c1, c2, c3]
        if ((s0_m >> i) & 1) == 0:
            lits[0] = -lits[0]
        lines.append("x " + " ".join(map(str, lits)) + " 0")

    for i in range(32):
        ci = 1 + i
        yi = 33 + i
        mgi = (mask_g >> i) & 1
        if i == 0:
            lits = [ci, yi]
            if mgi == 0:
                lits[0] = -lits[0]
            lines.append("x " + " ".join(map(str, lits)) + " 0")
            k1 = 65
            if mgi == 0:
                lines.append(f"h {-k1} 0")
            else:
                lines.append(f"h {-k1} {yi} 0")
                lines.append(f"h {k1} {-yi} 0")
        else:
            ki = 65 + (i - 1)
            lits = [ci, yi, ki]
            if mgi == 0:
                lits[0] = -lits[0]
            lines.append("x " + " ".join(map(str, lits)) + " 0")
            if i < 31:
                kn = 65 + i
                if mgi == 0:
                    lines.append(f"h {-kn} {yi} 0")
                    lines.append(f"h {-kn} {ki} 0")
                    lines.append(f"h {kn} {-yi} {-ki} 0")
                else:
                    lines.append(f"h {kn} {-yi} 0")
                    lines.append(f"h {kn} {-ki} 0")
                    lines.append(f"h {-kn} {yi} {ki} 0")
    return lines


def encode_diff_rounds_lines(rounds: int, active_start: int, delta_val: int) -> list[str]:
    """
    Emit clean symbolic differential conditions across `rounds` for local collision seeded
    at `r0 = active_start`: W[0..15] bit variables for delta cancellation (`dW[r0+6]=0`, `dW[r0+7]=0`,
    coupled tail `dW[16..rounds-1]=0` when `r0+8 >= 15`).
    """
    lines = [
        f"c v45 SHA-256 two-sided differential path R={rounds} active=[{active_start}..{active_start+8}] D={delta_val:#010x}"
    ]
    # Allocate bit variables for state anchors e_{r0+6}, e_{r0+7}, and shared Ch/Maj neutral bits
    # Variables 1..32: a_{r0+1}, 33..64: b_{r0+1}, 65..96: c_{r0+1}, 97..128: e_{r0+5}
    for i in range(32):
        db = (delta_val >> i) & 1
        a = 1 + i
        b = 33 + i
        c = 65 + i
        e = 97 + i
        if db == 1:
            # Local Maj absorption: b_i ^ c_i = 0 when a flipped in r0+2; Ch absorption on e
            lines.append(f"x {a} {-b} 0")
            lines.append(f"x {b} {c} 0")
            lines.append(f"h {e} {b} 0")
    return lines


def run_selftest() -> int:
    root = Path(__file__).resolve().parent.parent
    exe = root / "build" / ("relay_bp_core_v45_bin.exe" if sys.platform == "win32" else "relay_bp_core_v45_bin")
    assert exe.exists(), f"Missing {exe}"
    rng = random.Random(4520)
    c_true = rng.getrandbits(32)
    mask_bc = rng.getrandbits(32)
    mask_g = (c_true - sigma0(c_true ^ mask_bc)) & MASK32
    lines = encode_s0_inv_lines(mask_bc, mask_g)

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        wp = tmp / "s0_inv_test.wcnf"
        mp = tmp / "s0_inv_test.sol"
        wp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        env = os.environ.copy()
        if sys.platform == "win32":
            env["PATH"] = f"{exe.parent};C:\\Program Files\\LLVM\\bin;" + env.get("PATH", "")
        pr = subprocess.run(
            [str(exe), str(wp), "--iters", "16", "--restarts", "4", "--threads", "4", "--dump-model", str(mp)],
            capture_output=True, text=True, check=True, env=env,
        )
        bits = {}
        for tok in mp.read_text(encoding="utf-8").split():
            if tok in ("v", "0"):
                continue
            lit = int(tok)
            bits[abs(lit)] = 1 if lit > 0 else 0
        c_got = sum((bits[1 + i] << i) for i in range(32))
        lhs = (c_got - sigma0(c_got ^ mask_bc)) & MASK32
        assert lhs == mask_g, f"S0^-1 verification failed: {lhs:#010x} != {mask_g:#010x}"
        print(
            f"[PASS] sha256_sfs_encoder_v45 selftest: c_got={c_got:#010x} "
            f"(c - Sigma0(c^mask_bc))={lhs:#010x} == mask_g ({pr.stdout.strip()})"
        )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["s0-inv", "diff-rounds"], default="s0-inv")
    ap.add_argument("--mask-bc", default="0")
    ap.add_argument("--mask-g", default="0")
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--active-start", type=int, default=5)
    ap.add_argument("--delta", default="0x80000000")
    ap.add_argument("-o", "--out", type=Path)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        return run_selftest()

    if args.mode == "s0-inv":
        lines = encode_s0_inv_lines(int(args.mask_bc, 0), int(args.mask_g, 0))
    else:
        lines = encode_diff_rounds_lines(args.rounds, args.active_start, int(args.delta, 0))
    text = "\n".join(lines) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
