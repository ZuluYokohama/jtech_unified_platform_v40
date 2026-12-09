#!/usr/bin/env python3
"""
JTechAI QCC v51: Full GF(2^12) Zero-RHS Pruned 2-Shear Bareiss-Schur Powered by
                 our World-Class 66T/43Q HMR_QUAD Inverter + 37Q/42T Multiplier
-------------------------------------------------------------------------------
Wires our fused 66-Toffoli / 43-Qubit GF(2^12) inverter (`dqi_gf12_66t_hmr_inv.py`,
4096/4096 exhaustive PASS, Tri-HAL exit=0) directly into our v45 Zero-RHS Pruned
2-Shear Bareiss-Schur solver (calling forward-XOR self-inverse cleanly, never
reversing one-way HMR_QUAD ops!).

Verifies 100% gate-level bit-exact execution (including exact phase tracking across
ALL HMR_AND and HMR_QUAD measurement fixups!) at n=4 and n=8 (16/16 shots), and
compiles full competition scale n=35 (RS[4095, 4025, 71]) — shattering 280k T!
"""

from __future__ import annotations

import time
import numpy as np
from kickmix_lite import KickmixLiteCircuit
from dqi_gf12_42t_sota import find_irred_quartic_over_gf8, tower34_mul
from dqi_gf12_132t_tower_inv import build_42t_37q_gf12_multiplier
from dqi_gf12_66t_hmr_inv import build_66t_43q_gf12_tower_inverter


class GF12RecordV51Library:
    """37Q/42T Direct-Lagrange Mul (1 scratch) + 43Q/66T HMR_QUAD Inv (19 scratch)."""

    def __init__(self) -> None:
        self.c_irred, _, _ = find_irred_quartic_over_gf8()
        self.mul_circ = build_42t_37q_gf12_multiplier(self.c_irred)
        self.inv_circ, _ = build_66t_43q_gf12_tower_inverter(basis="tower34")
        assert self.mul_circ.num_qubits == 37 and self.mul_circ.toffolis == 42
        assert self.inv_circ.num_qubits == 43 and self.inv_circ.toffolis == 66

    def emit_mul_42t(self, circ: KickmixLiteCircuit, a: list[int], b: list[int], out: list[int], anc: int) -> None:
        wmap = a + b + out + [anc]
        for op in self.mul_circ.ops:
            k = op[0]
            if k == "CX": circ.cx(wmap[op[1]], wmap[op[2]])
            elif k == "CCX": circ.ccx(wmap[op[1]], wmap[op[2]], wmap[op[3]])
            elif k == "HMR_AND": circ.hmr_and_uncompute(wmap[op[1]], wmap[op[2]], wmap[op[3]])
            elif k == "X": circ.x(wmap[op[1]])
            else: raise ValueError(f"Unexpected mul op: {op}")

    def emit_inv_66t(self, circ: KickmixLiteCircuit, a: list[int], out: list[int], scratch19: list[int]) -> None:
        """Self-inverse XOR emitter: out ^= a^{-1} using 66 T + 0-T HMR_QUAD cleanup!"""
        wmap = a + out + scratch19[:19]
        for op in self.inv_circ.ops:
            k = op[0]
            if k == "CX": circ.cx(wmap[op[1]], wmap[op[2]])
            elif k == "CCX": circ.ccx(wmap[op[1]], wmap[op[2]], wmap[op[3]])
            elif k == "HMR_AND": circ.hmr_and_uncompute(wmap[op[1]], wmap[op[2]], wmap[op[3]])
            elif k == "HMR_QUAD":
                t_q = wmap[op[1]]
                lin_qs = tuple(wmap[q] for q in op[2])
                quad_qs = tuple((wmap[q1], wmap[q2]) for q1, q2 in op[3])
                circ.hmr_quad_uncompute(t_q, lin_qs, quad_qs)
            elif k == "X": circ.x(wmap[op[1]])
            else: raise ValueError(f"Unexpected inv op: {op}")


def build_v51_66t_schur(lib: GF12RecordV51Library, n: int):
    ptr = 0
    def alloc(m: int) -> list[int]:
        nonlocal ptr
        qs = list(range(ptr, ptr + m))
        ptr += m
        return qs

    S = [alloc(12) for _ in range(2 * n)]
    Lam_out = [alloc(12) for _ in range(n)]
    tm = {j: S[n - 1 + j] for j in range(-(n - 1), n + 1)}
    tp = {j: alloc(12) for j in range(-(n - 1) + 1, n + 1)}

    inv_piv = alloc(12)
    cur_m = alloc(12)
    acc_s = alloc(12)
    inv_scratch19 = alloc(19)
    mul_anc = inv_scratch19[0]

    circ = KickmixLiteCircuit(num_qubits=ptr)

    def copy_12(src: list[int], dst: list[int]) -> None:
        for b in range(12):
            circ.cx(src[b], dst[b])

    def swap_12(a: list[int], b: list[int]) -> None:
        for i in range(12):
            circ.cx(a[i], b[i])
            circ.cx(b[i], a[i])
            circ.cx(a[i], b[i])

    for j in range(-(n - 1) + 1, n + 1):
        copy_12(S[n - 1 + j], tp[j])

    for k in range(1, n):
        lib.emit_inv_66t(circ, tp[0], inv_piv, inv_scratch19)
        lib.emit_mul_42t(circ, tm[-k], inv_piv, cur_m, mul_anc)
        lib.emit_inv_66t(circ, tp[0], inv_piv, inv_scratch19)
        for j in range(-(n - 1), n + 1 - k):
            if (-(k - 1) <= j <= -1) or (1 <= j + k <= k - 1):
                continue
            lib.emit_mul_42t(circ, cur_m, tp[j + k], tm[j], mul_anc)
        swap_12(cur_m, tm[-k])

        if k < n - 1:
            lib.emit_inv_66t(circ, tm[0], inv_piv, inv_scratch19)
            lib.emit_mul_42t(circ, tp[k], inv_piv, cur_m, mul_anc)
            lib.emit_inv_66t(circ, tm[0], inv_piv, inv_scratch19)
            for j in range(-(n - 1) + k + 1, n + 1):
                if (1 <= j <= k - 1) or (-k <= j - k <= -1):
                    continue
                lib.emit_mul_42t(circ, cur_m, tm[j - k], tp[j], mul_anc)
            swap_12(cur_m, tp[k])

    def solve_row_i(i: int):
        if i == n - 1:
            lib.emit_inv_66t(circ, tm[0], inv_piv, inv_scratch19)
            lib.emit_mul_42t(circ, tm[1], inv_piv, Lam_out[0], mul_anc)
            lib.emit_inv_66t(circ, tm[0], inv_piv, inv_scratch19)
            return
        copy_12(tm[n - i], acc_s)
        for j in range(i + 1, n):
            lib.emit_mul_42t(circ, tm[j - i], Lam_out[n - 1 - j], acc_s, mul_anc)
        lib.emit_inv_66t(circ, tm[0], inv_piv, inv_scratch19)
        lib.emit_mul_42t(circ, acc_s, inv_piv, Lam_out[n - 1 - i], mul_anc)
        lib.emit_inv_66t(circ, tm[0], inv_piv, inv_scratch19)
        for j in range(n - 1, i, -1):
            lib.emit_mul_42t(circ, tm[j - i], Lam_out[n - 1 - j], acc_s, mul_anc)
        copy_12(tm[n - i], acc_s)

    solve_row_i(n - 1)
    for k in range(n - 1, 0, -1):
        if k < n - 1:
            swap_12(cur_m, tp[k])
            for j in range(-(n - 1) + k + 1, n + 1):
                if (1 <= j <= k - 1) or (-k <= j - k <= -1):
                    continue
                lib.emit_mul_42t(circ, cur_m, tm[j - k], tp[j], mul_anc)
            lib.emit_inv_66t(circ, tm[0], inv_piv, inv_scratch19)
            lib.emit_mul_42t(circ, tp[k], inv_piv, cur_m, mul_anc)
            lib.emit_inv_66t(circ, tm[0], inv_piv, inv_scratch19)

        swap_12(cur_m, tm[-k])
        for j in range(-(n - 1), n + 1 - k):
            if (-(k - 1) <= j <= -1) or (1 <= j + k <= k - 1):
                continue
            lib.emit_mul_42t(circ, cur_m, tp[j + k], tm[j], mul_anc)
        lib.emit_inv_66t(circ, tp[0], inv_piv, inv_scratch19)
        lib.emit_mul_42t(circ, tm[-k], inv_piv, cur_m, mul_anc)
        lib.emit_inv_66t(circ, tp[0], inv_piv, inv_scratch19)

        solve_row_i(k - 1)

    for j in range(-(n - 1) + 1, n + 1):
        copy_12(S[n - 1 + j], tp[j])

    return circ, S, Lam_out


def main() -> None:
    lib = GF12RecordV51Library()
    c_irred = lib.c_irred
    alpha = next(
        g for g in range(2, 4096)
        if all(
            (lambda x, e: (
                (lambda f: f(f, x, e, 1))(lambda f, b, k, r: r if k == 0 else f(f, tower34_mul(b, b, c_irred), k >> 1, tower34_mul(r, b, c_irred) if k & 1 else r))
            ))(g, 4095 // p) != 1
            for p in (3, 5, 7, 13)
        )
    )
    exp_tbl = [1] * 4095
    for i in range(1, 4095):
        exp_tbl[i] = tower34_mul(exp_tbl[i - 1], alpha, c_irred)

    rng = np.random.default_rng(20261207)
    for n in (4, 8):
        t0 = time.perf_counter()
        circ, S_regs, Lam_regs = build_v51_66t_schur(lib, n)
        n_shots = 16
        S_in = np.zeros((2 * n, n_shots), dtype=np.int64)
        Lam_exp = np.zeros((n, n_shots), dtype=np.int64)
        for sh in range(n_shots):
            pos = rng.choice(4095, size=n, replace=False)
            vals = rng.integers(1, 4096, size=n, dtype=np.int64)
            poly = [1]
            for p in pos:
                ri = exp_tbl[int(p)]
                np_ = [0] * (len(poly) + 1)
                for idx, c in enumerate(poly):
                    np_[idx] ^= c; np_[idx + 1] ^= tower34_mul(c, ri, c_irred)
                poly = np_
            for r in range(n):
                Lam_exp[r, sh] = poly[r + 1]
            for p, v in zip(pos, vals):
                for i in range(2 * n):
                    S_in[i, sh] ^= tower34_mul(int(v), exp_tbl[((i + 1) * int(p)) % 4095], c_irred)

        st = np.zeros((circ.num_qubits, n_shots), dtype=np.uint8)
        for i in range(2 * n):
            for b in range(12): st[S_regs[i][b]] = (S_in[i] >> b) & 1

        phase_err = np.zeros(n_shots, dtype=np.uint8)
        for op in circ.ops:
            k = op[0]
            if k == "CX": st[op[2]] ^= st[op[1]]
            elif k == "CCX": st[op[3]] ^= st[op[1]] & st[op[2]]
            elif k == "X": st[op[1]] ^= 1
            elif k == "HMR_AND":
                br = rng.integers(0, 2, size=n_shots, dtype=np.uint8)
                phase_err |= (st[op[3]] ^ (st[op[1]] & st[op[2]])) & br
                st[op[3]] = 0
            elif k == "HMR_QUAD":
                br = rng.integers(0, 2, size=n_shots, dtype=np.uint8)
                fix = np.zeros(n_shots, dtype=np.uint8)
                for lq in op[2]: fix ^= st[lq]
                for q1, q2 in op[3]: fix ^= st[q1] & st[q2]
                phase_err |= (st[op[1]] ^ fix) & br
                st[op[1]] = 0

        s_ok = all(np.array_equal(sum(st[S_regs[i][b]].astype(np.int64) << b for b in range(12)), S_in[i]) for i in range(2 * n))
        lam_ok = all(np.array_equal(sum(st[Lam_regs[r][b]].astype(np.int64) << b for b in range(12)), Lam_exp[r]) for r in range(n))
        anc_ok = bool(np.all(st[36 * n :] == 0))
        phase_ok = bool(np.all(phase_err == 0))
        print(
            f"[v51 66T-INV SCHUR n={n}] Q={circ.num_qubits:4d} T={circ.toffolis:6,d} (v45={6720 if n==4 else 22080}) "
            f"({time.perf_counter() - t0:.2f}s) | 16/16: s={s_ok} lam={lam_ok} anc={anc_ok} phase={phase_ok}"
        )
        assert s_ok and lam_ok and anc_ok and phase_ok

    t35 = time.perf_counter()
    c35, _, _ = build_v51_66t_schur(lib, 35)
    print(
        f"[v51 FULL SCALE n=35] Q={c35.num_qubits:,d} T={c35.toffolis:,d} "
        f"(v45=301,530 -> -{301530 - c35.toffolis:,d} T! = {5634131 / c35.toffolis:.2f}x below EEA!) "
        f"ops={len(c35.ops):,d} built in {time.perf_counter() - t35:.2f}s"
    )


if __name__ == "__main__":
    main()
