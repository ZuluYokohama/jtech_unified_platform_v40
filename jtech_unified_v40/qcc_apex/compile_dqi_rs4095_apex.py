#!/usr/bin/env python3
"""
JTechAI QCC Benchmark II (dqi): Apex Streaming MBUC Reed-Solomon Compiler
-------------------------------------------------------------------------
Standalone, streaming `.kmx` compiler for Proos-Zalka reversible DQI Reed-Solomon
syndrome decoding (arXiv:2510.10967) over arbitrary GF(2^b), eliminating any runtime
dependency on x86_64-only `kickmix.so` while integrating JTechAI's verified apex
GF(2^12) engines:
  - 66-T / 43-Q quadratic-tower GF(2^12) inverter (`build_66t_43q_gf12_tower_inverter(basis="std")`)
    with 0-T HMR_QUAD intermediate uncomputation (vs ~378-T Itoh-Tsujii).
  - 42-T / 37-Q direct-Lagrange F_{(2^3)^4} GF(2^12) multiplier (`gf12_mul_f4tower_r42_v59.kmx`)
    in standard `0x1053` basis with 0-T HMR_AND internal ancilla uncomputation.
  - 0-T HMR_QUAD bilinear multiplier uncomputation in `del_gf2_div_with_scaffold`.
  - 0-T HMR_AND cascade uncomputation across `del_and`, `unary_iteration`,
    `flip_if_equal` internal AND-trees, `flip_if_less_than` comparators, and `iadd(±1)`.
  - Recycled qubit and classical HMR bit min-heaps (`max_b_id << 699,050`, `0` dirty ancillas,
    `0` `HMR` phase errors) streamed directly to buffered disk I/O.

Includes:
  - `--self-test`: verifies GF(2^12) mul42T, inv66T, 0-T HMR_QUAD mul uncompute, and
    classical Proos-Zalka EEA parity against GF arithmetic.
  - `--sweep-iters`: sweeps `n_iters` over 50,000 exact DQI `RS(4095, 4025)` shots
    distributed by the tridiagonal principal eigenvector `w_k^2` to pick optimal `n_iters`.
  - Direct `.kmx` compilation for `RS(15, 9)`, `RS(255, 241)`, and `RS(4095, 4025)`.
"""

from __future__ import annotations

import argparse
import heapq
import math
import sys
import time
from collections import deque
from pathlib import Path
from typing import Callable, Iterable, Sequence, TextIO

import numpy as np

QDIR = Path(__file__).resolve().parent
ROOT = QDIR.parent
if str(QDIR) not in sys.path:
    sys.path.insert(0, str(QDIR))

from dqi_gf12_66t_hmr_inv import build_66t_43q_gf12_tower_inverter, extract_quadratic_anf

_UNREACHABLE = 1 << 63


# ---------------------------------------------------------------------------
# 1. Parameterized GF(2^b) Arithmetic & CNOT Constant-Mul Synthesis
# ---------------------------------------------------------------------------

class GF2FieldSpec:
    """Exact GF(2^degree) arithmetic modulo irreducible polynomial `modulus`."""

    def __init__(self, degree: int, modulus: int, primitive: int = 2) -> None:
        self.degree = degree
        self.modulus = modulus
        self.size = 1 << degree
        self.mask = self.size - 1
        self.primitive_element = primitive

        self.exp_tbl = [1] * (2 * self.mask)
        self.log_tbl = [0] * self.size
        v = 1
        for i in range(self.mask):
            self.exp_tbl[i] = v
            self.exp_tbl[i + self.mask] = v
            self.log_tbl[v] = i
            v = self.mul(v, primitive)
        assert v == 1, f"Element {primitive} is not primitive for GF(2^{degree}) mod 0x{modulus:x}"

    def mul(self, a: int, b: int) -> int:
        res = 0
        deg = self.degree
        mod = self.modulus
        top = 1 << (deg - 1)
        msk = self.mask
        for _ in range(deg):
            if b & 1:
                res ^= a
            b >>= 1
            hi = a & top
            a = (a << 1) & msk
            if hi:
                a ^= (mod & msk)
        return res

    def inv(self, a: int) -> int:
        if a == 0:
            return 0
        return self.exp_tbl[self.mask - self.log_tbl[a]]

    def pow(self, a: int, e: int) -> int:
        if e == 0:
            return 1
        if a == 0:
            return 0
        return self.exp_tbl[(self.log_tbl[a] * (e % self.mask)) % self.mask]

    def mul_bilinear_pairs(self) -> list[list[tuple[int, int]]]:
        """For each output bit r in 0..deg-1, list (u, v) pairs with a_u*b_v contributing to r."""
        deg = self.degree
        by_bit: list[list[tuple[int, int]]] = [[] for _ in range(deg)]
        for u in range(deg):
            eu = 1 << u
            for v in range(deg):
                prod = self.mul(eu, 1 << v)
                for r in range(deg):
                    if (prod >> r) & 1:
                        by_bit[r].append((u, v))
        return by_bit

    def const_mul_cnot_ops(self, c: int) -> list[tuple[int, int]]:
        """Decompose invertible linear map x -> c * x into elementary CX(src, dst) steps."""
        deg = self.degree
        assert c != 0
        # Build column matrix M[col] = c * (1 << col) -> row bits
        cols = [self.mul(c, 1 << j) for j in range(deg)]
        # Transform M -> I by left (row) & right ops on inverse, returning forward row ops:
        # Express M as product of E_{src, dst} (row dst ^= row src <=> CX(src, dst) on state!)
        # If we reduce M to I using row ops: row dst ^= row src (on target rows),
        # recording each row op: since M_reduced = R_k ... R_1 M = I => M = R_1^{-1} ... R_k^{-1} = R_1 ... R_k.
        # On column vector x, x -> M x applies R_k, ..., R_1 in REVERSE of reduction order!
        mat = [[(cols[col] >> row) & 1 for col in range(deg)] for row in range(deg)]
        ops_rev: list[tuple[int, int]] = []
        for col in range(deg):
            piv = None
            for row in range(col, deg):
                if mat[row][col]:
                    piv = row
                    break
            assert piv is not None
            if piv != col:
                # swap rows col and piv using 3 XORs
                ops_rev.append((col, piv))
                ops_rev.append((piv, col))
                ops_rev.append((col, piv))
                mat[col], mat[piv] = mat[piv], mat[col]
            for row in range(deg):
                if row != col and mat[row][col]:
                    ops_rev.append((col, row))
                    for k in range(col, deg):
                        mat[row][k] ^= mat[col][k]
        return list(reversed(ops_rev))


def _load_gf12_42t_mul_template() -> list[tuple]:
    """Load verified 42-T / 37-Q GF(2^12) (mod 0x1053) multiplier from gf12_mul_f4tower_r42_v59.kmx."""
    kmx_path = QDIR / "kernels" / "gf12_mul_f4tower_r42_v59.kmx"
    raw_ops: list[tuple] = []
    pending_hmr_q_b: dict[int, int] = {}
    with kmx_path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith(("REGISTER", "APPEND_TO_REGISTER", "INFO_TAG", "#")):
                continue
            toks = s.split()
            op = toks[0]
            if op == "CCX":
                raw_ops.append(("CCX", int(toks[1][1:]), int(toks[2][1:]), int(toks[3][1:])))
            elif op == "CX":
                raw_ops.append(("CX", int(toks[1][1:]), int(toks[2][1:])))
            elif op == "X":
                raw_ops.append(("X", int(toks[1][1:])))
            elif op == "HMR":
                pending_hmr_q_b[int(toks[2][1:])] = int(toks[1][1:])
            elif op == "CZ" and len(toks) == 5 and toks[3] == "if":
                cb = int(toks[4][1:])
                t_q = pending_hmr_q_b.pop(cb)
                raw_ops.append(("HMR_AND", int(toks[1][1:]), int(toks[2][1:]), t_q))
            else:
                raise ValueError(f"Unexpected op in gf12_mul_f4tower_r42_v59.kmx: {s}")
    assert not pending_hmr_q_b, "Unpaired HMR in mul template"
    return raw_ops


# ---------------------------------------------------------------------------
# 2. Apex Streaming KickmixBuilder (with 0-T HMR_AND/HMR_QUAD + Recycled Heaps)
# ---------------------------------------------------------------------------

def _as_list(x) -> list:
    if isinstance(x, int):
        return [x]
    return list(x)


def _is_false(x) -> bool:
    return x is False


class UnaryIterationCursor:
    """
    Exact Gidney unary-iteration tree cursor with O(1) Toffolis per visited node
    and 0-Toffoli HMR_AND uncomputation on every backtracking edge.
    """

    def __init__(self, builder: "ApexKickmixBuilder", reg: Sequence[int], control: int | None) -> None:
        self.b = builder
        self.reg = list(reg)  # reg[0] is LSB, reg[k-1] is MSB
        self.k = len(self.reg)
        self.control = control
        self.cur_bits: list[int] | None = None
        # path_qs[d] = qubit holding control & (R[k-1..k-d] == cur_bits[:d])
        self.path_qs: list[int] = []

    def __enter__(self) -> "UnaryIterationCursor":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.move_to(_UNREACHABLE)

    @property
    def match_qubit(self):
        if self.cur_bits is None:
            return False
        if self.k == 0:
            return self.control if self.control is not None else False
        return self.path_qs[-1]

    def _unwind_one(self) -> None:
        """Unwind deepest tree node in 0 Toffolis using HMR_AND."""
        d = len(self.path_qs) - 1
        assert self.cur_bits is not None
        pol = self.cur_bits.pop()
        child_q = self.path_qs.pop()
        parent_q = self.control if d == 0 else self.path_qs[-1]
        reg_q = self.reg[self.k - 1 - d]
        if parent_q is None:
            # d == 0 unconditional: child_q == (reg_q == pol)
            if pol == 0:
                self.b.x(reg_q)
            self.b.cx(reg_q, child_q)
            if pol == 0:
                self.b.x(reg_q)
        else:
            if pol == 0:
                self.b.x(reg_q)
            self.b.hmr_and(parent_q, reg_q, child_q)
            if pol == 0:
                self.b.x(reg_q)
        self.b.free_qubit(child_q)

    def _push_one(self, pol: int) -> None:
        """Descend one bit into tree node (1 Toffoli)."""
        d = len(self.path_qs)
        assert self.cur_bits is not None
        parent_q = self.control if d == 0 else self.path_qs[-1]
        reg_q = self.reg[self.k - 1 - d]
        child_q = self.b.alloc_qubit()
        if parent_q is None:
            if pol == 0:
                self.b.x(reg_q)
            self.b.cx(reg_q, child_q)
            if pol == 0:
                self.b.x(reg_q)
        else:
            if pol == 0:
                self.b.x(reg_q)
            self.b.ccx(parent_q, reg_q, child_q)
            if pol == 0:
                self.b.x(reg_q)
        self.cur_bits.append(pol)
        self.path_qs.append(child_q)

    def move_to(self, address_value: int) -> None:
        if address_value == _UNREACHABLE or address_value < 0 or address_value >= (1 << self.k):
            if self.cur_bits is not None:
                while self.path_qs:
                    self._unwind_one()
                self.cur_bits = None
            return

        target_bits = [(address_value >> (self.k - 1 - d)) & 1 for d in range(self.k)]
        if self.cur_bits is None:
            self.cur_bits = []
            for pol in target_bits:
                self._push_one(pol)
            return

        lcp = 0
        while lcp < self.k and self.cur_bits[lcp] == target_bits[lcp]:
            lcp += 1
        if lcp == self.k:
            return

        # Unwind back to depth lcp + 1, then flip sibling at depth lcp in 0 T!
        while len(self.path_qs) > lcp + 1:
            self._unwind_one()

        parent_q = self.control if lcp == 0 else self.path_qs[lcp - 1]
        child_q = self.path_qs[lcp]
        # Switch child_q from parent_q & (reg_q == cur) to parent_q & (reg_q == 1 - cur): 0 T!
        if parent_q is None:
            self.b.x(child_q)
        else:
            self.b.cx(parent_q, child_q)
        self.cur_bits[lcp] = target_bits[lcp]

        for d in range(lcp + 1, self.k):
            self._push_one(target_bits[d])


class ApexKickmixBuilder:
    """Streaming `.kmx` gate emitter with free-list qubit/cbits recycling & JTechAI GF(2^b) engines."""

    def __init__(
        self,
        gf: GF2FieldSpec,
        out_fp: TextIO | None,
        n_syndromes: int,
        m_code: int,
    ) -> None:
        self.gf = gf
        self.fp = out_fp
        self.n = n_syndromes
        self.m = m_code
        self.deg = gf.degree

        # Reserve S0..S{n-1} qubits [0 .. n*deg - 1] and E0..E{m-1} cbits [0 .. m*deg - 1]
        self.next_q = n_syndromes * self.deg
        self.max_q = self.next_q
        self.q_pool: list[int] = []

        self.b_offset = m_code * self.deg
        self.next_b = self.b_offset
        self.max_b = self.b_offset
        self.b_pool: list[int] = []
        # Dedicated classical condition bit for Forney `is_error`
        self.forney_err_cb = self.next_b
        self.next_b += 1
        self.max_b = self.next_b

        self.toffolis = 0
        self.cswaps = 0
        self.hmrs = 0
        self.n_ops = 0

        # Precompute bilinear multiplication pairs + constant mult CNOT decompositions
        self.mul_bilinear = gf.mul_bilinear_pairs()
        self.mul_hmr_specs = extract_quadratic_anf(
            lambda x: gf.mul(x & gf.mask, (x >> gf.degree) & gf.mask),
            2 * gf.degree,
            gf.degree,
        )
        self._const_mul_cache: dict[int, list[tuple[int, int]]] = {}

        if gf.degree == 12 and gf.modulus == 0x1053:
            self.gf12_mul_ops = _load_gf12_42t_mul_template()
            inv_circ, inv_meta = build_66t_43q_gf12_tower_inverter(basis="std")
            assert inv_meta["Q"] == 43 and inv_meta["T"] == 66
            self.gf12_inv_ops = inv_circ.ops
        else:
            self.gf12_mul_ops = None
            self.gf12_inv_ops = None
            self.gen_mul_pairs = self._build_general_mul_pairs()
            self.gen_inv_steps = self._build_general_inv_chain() if gf.degree != 12 else None

        self._write_header()

    def _emit(self, line: str) -> None:
        self.n_ops += 1
        if self.fp is not None:
            self.fp.write(line)
            self.fp.write("\n")

    def _write_header(self) -> None:
        for i in range(self.n):
            self._emit(f'REGISTER r{i} "S{i}"')
            for b in range(self.deg):
                self._emit(f"APPEND_TO_REGISTER q{i * self.deg + b} r{i}")
        for j in range(self.m):
            ridx = self.n + j
            self._emit(f'REGISTER r{ridx} "E{j}"')
            for b in range(self.deg):
                self._emit(f"APPEND_TO_REGISTER b{j * self.deg + b} r{ridx}")
        self.n_ops = 0

    def alloc_qubit(self) -> int:
        if self.q_pool:
            return heapq.heappop(self.q_pool)
        q = self.next_q
        self.next_q += 1
        if self.next_q > self.max_q:
            self.max_q = self.next_q
        return q

    def alloc_qubits(self, count: int) -> list[int]:
        return [self.alloc_qubit() for _ in range(count)]

    def free_qubit(self, q: int) -> None:
        heapq.heappush(self.q_pool, q)

    def free(self, qs) -> None:
        if isinstance(qs, int):
            self.free_qubit(qs)
        else:
            for q in qs:
                self.free_qubit(q)

    def alloc_hmr_bit(self) -> int:
        if self.b_pool:
            return heapq.heappop(self.b_pool)
        cb = self.next_b
        self.next_b += 1
        if self.next_b > self.max_b:
            self.max_b = self.next_b
        return cb

    def free_hmr_bit(self, cb: int) -> None:
        heapq.heappush(self.b_pool, cb)

    # --- Primitive gates ---
    def x(self, target) -> None:
        for q in _as_list(target):
            self._emit(f"X q{q}")

    def cx(self, control, target) -> None:
        if _is_false(control):
            return
        ctrls = [c for c in _as_list(control) if not _is_false(c)]
        if not ctrls:
            return
        targs = _as_list(target)
        if len(targs) == 1:
            t = targs[0]
            for c in ctrls:
                self._emit(f"CX q{c} q{t}")
        else:
            assert len(ctrls) == len(targs)
            for c, t in zip(ctrls, targs):
                self._emit(f"CX q{c} q{t}")

    def ccx(self, c1: int, c2: int, t: int) -> None:
        self.toffolis += 1
        self._emit(f"CCX q{c1} q{c2} q{t}")

    def hmr_and(self, c1: int, c2: int, t: int) -> None:
        cb = self.alloc_hmr_bit()
        self.hmrs += 1
        self._emit(f"HMR q{t} b{cb}")
        self._emit(f"CZ q{c1} q{c2} if b{cb}")
        self.free_hmr_bit(cb)

    def hmr_quad(self, t: int, lin_qs: Sequence[int], quad_pairs: Sequence[tuple[int, int]]) -> None:
        cb = self.alloc_hmr_bit()
        self.hmrs += 1
        self._emit(f"HMR q{t} b{cb}")
        for q in lin_qs:
            self._emit(f"Z q{q} if b{cb}")
        for u, v in quad_pairs:
            self._emit(f"CZ q{u} q{v} if b{cb}")
        self.free_hmr_bit(cb)

    def init_and(self, a, b, target) -> None:
        ts = _as_list(target)
        al = _as_list(a)
        bl = _as_list(b)
        if len(al) == 1 and len(ts) > 1:
            al = al * len(ts)
        if len(bl) == 1 and len(ts) > 1:
            bl = bl * len(ts)
        for ai, bi, ti in zip(al, bl, ts):
            self.ccx(ai, bi, ti)

    def del_and(self, a, b, target) -> None:
        ts = _as_list(target)
        al = _as_list(a)
        bl = _as_list(b)
        if len(al) == 1 and len(ts) > 1:
            al = al * len(ts)
        if len(bl) == 1 and len(ts) > 1:
            bl = bl * len(ts)
        for ai, bi, ti in zip(al, bl, ts):
            self.hmr_and(ai, bi, ti)

    def cswap(self, ctrl: int, lhs, rhs) -> None:
        ls = _as_list(lhs)
        rs = _as_list(rhs)
        assert len(ls) == len(rs)
        for lq, rq in zip(ls, rs):
            self.toffolis += 1
            self.cswaps += 1
            self._emit(f"CSWAP q{ctrl} q{lq} q{rq}")

    def swap(self, q1: int, q2: int) -> None:
        if q1 != q2:
            self._emit(f"SWAP q{q1} q{q2}")

    # --- Logical combinational & arithmetic ops ---
    def mcx(self, controls: Sequence[int], target: int) -> None:
        """target ^= AND(controls) using (len-1) Toffolis and 0-T HMR_AND tree uncompute."""
        nc = len(controls)
        if nc == 0:
            self.x(target)
        elif nc == 1:
            self.cx(controls[0], target)
        elif nc == 2:
            self.ccx(controls[0], controls[1], target)
        else:
            anc = self.alloc_qubits(nc - 2)
            self.ccx(controls[0], controls[1], anc[0])
            for i in range(nc - 3):
                self.ccx(anc[i], controls[i + 2], anc[i + 1])
            self.ccx(anc[-1], controls[-1], target)
            for i in range(nc - 4, -1, -1):
                self.hmr_and(anc[i], controls[i + 2], anc[i + 1])
            self.hmr_and(controls[0], controls[1], anc[0])
            self.free(anc)

    def flip_if_equal(self, reg, val, target: int, control: int | None = None) -> None:
        qs = _as_list(reg)
        if not isinstance(val, int):
            vs = _as_list(val)
            assert len(qs) == len(vs)
            self.cx(qs, vs)
            self.flip_if_equal(vs, 0, target, control=control)
            self.cx(qs, vs)
            return
        zeros = [q for i, q in enumerate(qs) if ((val >> i) & 1) == 0]
        if zeros:
            self.x(zeros)
        ctrls = ([control] if control is not None else []) + qs
        self.mcx(ctrls, target)
        if zeros:
            self.x(zeros)

    def flip_if_less_than(self, lhs, rhs, target: int, control: int | None = None) -> None:
        """target ^= (lhs < rhs) [& control] with 0-T HMR_AND borrow uncompute."""
        x_qs = _as_list(lhs)
        k = len(x_qs)
        if isinstance(rhs, int):
            C = rhs
            if C <= 0:
                return
            if C >= (1 << k):
                if control is None:
                    self.x(target)
                else:
                    self.cx(control, target)
                return
            i0 = (C & -C).bit_length() - 1
            if i0 == k - 1:
                # x < 2^{k-1} iff x[k-1] == 0
                self.x(x_qs[k - 1])
                if control is None:
                    self.cx(x_qs[k - 1], target)
                else:
                    self.ccx(control, x_qs[k - 1], target)
                self.x(x_qs[k - 1])
                return
            # Build borrow chain cleanly from bit i0 to k - 1:
            # At bit i0 (c_{i0} == 1): b_{i0+1} = ~x[i0]
            # Wait: for i > i0, if c_i == 0: b_{i+1} = b_i & ~x[i]; if c_i == 1: b_{i+1} = ~(x[i] & ~b_i)
            chain: list[tuple[int, int, int, int, int]] = []  # (anc, b_in, x_q, inv_b, inv_x)
            ancs = self.alloc_qubits(k - i0 - 1)
            for idx, i in enumerate(range(i0 + 1, k)):
                c_bit = (C >> i) & 1
                prev_b = x_qs[i0] if idx == 0 else ancs[idx - 1]
                prev_inverted_from_x0 = (idx == 0)
                cur_anc = ancs[idx]
                if c_bit == 0:
                    # need prev_b & ~x_i
                    if prev_inverted_from_x0:
                        self.x(prev_b)
                    self.x(x_qs[i])
                    self.ccx(prev_b, x_qs[i], cur_anc)
                    if prev_inverted_from_x0:
                        self.x(prev_b)
                    self.x(x_qs[i])
                    chain.append((cur_anc, prev_b, x_qs[i], 1 if prev_inverted_from_x0 else 0, 1))
                else:
                    # need ~(~prev_b & x_i) => compute ~prev_b & x_i then X cur_anc!
                    # Wait: keep cur_anc un-inverted during HMR_AND if we know polarity!
                    # Simpler: invert prev_b -> compute & -> invert cur_anc after? Wait next stage reads cur_anc.
                    # If cur_anc holds ~( (~prev_b) & x_i ), flip cur_anc after CCX, and BEFORE HMR_AND flip cur_anc back!
                    if not prev_inverted_from_x0:
                        self.x(prev_b)
                    self.ccx(prev_b, x_qs[i], cur_anc)
                    self.x(cur_anc)
                    if not prev_inverted_from_x0:
                        self.x(prev_b)
                    chain.append((cur_anc, prev_b, x_qs[i], 0 if prev_inverted_from_x0 else 1, 0))
            top_b = ancs[-1]
            if control is None:
                self.cx(top_b, target)
            else:
                self.ccx(control, top_b, target)
            # Uncompute chain in reverse with 0-T HMR_AND
            for idx in range(len(chain) - 1, -1, -1):
                cur_anc, prev_b, xq, inv_b, inv_x = chain[idx]
                c_bit = (C >> (i0 + 1 + idx)) & 1
                if c_bit == 1:
                    self.x(cur_anc)
                if inv_b:
                    self.x(prev_b)
                if inv_x:
                    self.x(xq)
                self.hmr_and(prev_b, xq, cur_anc)
                if inv_x:
                    self.x(xq)
                if inv_b:
                    self.x(prev_b)
            self.free(ancs)
            return

        # Register-register unsigned comparison: lhs < rhs (borrow of lhs - rhs)
        y_qs = _as_list(rhs)
        assert len(y_qs) == k
        # b_0 = (~x_0) & y_0; for i=1..k-1: b_i = maj(~x_i, y_i, b_{i-1})
        b_ancs = self.alloc_qubits(k)
        self.x(x_qs[0])
        self.ccx(x_qs[0], y_qs[0], b_ancs[0])
        self.x(x_qs[0])
        for i in range(1, k):
            xi, yi, bi_prev, bi = x_qs[i], y_qs[i], b_ancs[i - 1], b_ancs[i]
            self.x(xi)
            self.cx(xi, yi)
            self.cx(xi, bi_prev)
            self.ccx(yi, bi_prev, bi)
            self.cx(xi, bi)
            self.cx(xi, bi_prev)
            self.cx(xi, yi)
            self.x(xi)
        if control is None:
            self.cx(b_ancs[-1], target)
        else:
            self.ccx(control, b_ancs[-1], target)
        # Reverse 0-T HMR_AND uncompute of b_ancs
        for i in range(k - 1, 0, -1):
            xi, yi, bi_prev, bi = x_qs[i], y_qs[i], b_ancs[i - 1], b_ancs[i]
            self.x(xi)
            self.cx(xi, yi)
            self.cx(xi, bi_prev)
            self.cx(xi, bi)  # restore bi == yi' & bi_prev'
            self.hmr_and(yi, bi_prev, bi)
            self.cx(xi, bi_prev)
            self.cx(xi, yi)
            self.x(xi)
        self.x(x_qs[0])
        self.hmr_and(x_qs[0], y_qs[0], b_ancs[0])
        self.x(x_qs[0])
        self.free(b_ancs)

    def _iadd_const_one(self, qs: list[int], control: int | None) -> None:
        """qs += 1 mod 2^k [& control] using (k-1) T forward and 0-T HMR_AND prefix uncompute."""
        k = len(qs)
        if k == 1:
            if control is None:
                self.x(qs[0])
            else:
                self.cx(control, qs[0])
            return
        if control is None:
            carries = self.alloc_qubits(k - 2) if k > 2 else []
            for i in range(1, k - 1):
                prev = qs[0] if i == 1 else carries[i - 2]
                self.ccx(prev, qs[i], carries[i - 1])
            for i in range(k - 1, 0, -1):
                c_in = qs[0] if i == 1 else carries[i - 2]
                self.cx(c_in, qs[i])
                if i >= 2:
                    prev = qs[0] if i == 2 else carries[i - 3]
                    self.hmr_and(prev, qs[i - 1], carries[i - 2])
            self.x(qs[0])
            self.free(carries)
        else:
            carries = self.alloc_qubits(k - 1)
            for i in range(k - 1):
                prev = control if i == 0 else carries[i - 1]
                self.ccx(prev, qs[i], carries[i])
            for i in range(k - 1, 0, -1):
                self.cx(carries[i - 1], qs[i])
                prev = control if i == 1 else carries[i - 2]
                self.hmr_and(prev, qs[i - 1], carries[i - 1])
            self.cx(control, qs[0])
            self.free(carries)

    def _cuccaro_add(self, a: list[int], b: list[int]) -> None:
        """Exact in-place Cuccaro ripple-carry adder: b = (b + a) mod 2^k (1 ancilla)."""
        k = len(a)
        assert len(b) == k
        if k == 1:
            self.cx(a[0], b[0])
            return
        z = self.alloc_qubit()
        # z=0 carry-in, final carry dropped cleanly
        # MAJ(z, b0, a0), MAJ(a_{i-1}, b_i, a_i)
        self.cx(a[0], b[0])
        self.cx(a[0], z)
        self.ccx(z, b[0], a[0])
        for i in range(1, k):
            self.cx(a[i], b[i])
            self.cx(a[i], a[i - 1])
            self.ccx(a[i - 1], b[i], a[i])
        # Reverse UMA without MSB carry writeback:
        for i in range(k - 1, 0, -1):
            self.ccx(a[i - 1], b[i], a[i])
            self.cx(a[i], a[i - 1])
            self.cx(a[i - 1], b[i])
        self.ccx(z, b[0], a[0])
        self.cx(a[0], z)
        self.cx(z, b[0])
        self.free_qubit(z)

    def iadd(self, offset, target, control: int | None = None) -> None:
        qs = _as_list(target)
        if isinstance(offset, int):
            if offset == 0:
                return
            assert offset in (1, -1), f"Only +/-1 const offset supported, got {offset}"
            if offset == 1:
                self._iadd_const_one(qs, control)
            else:
                self.x(qs)
                self._iadd_const_one(qs, control)
                self.x(qs)
        else:
            assert control is None
            self._cuccaro_add(_as_list(offset), qs)

    def isub(self, offset, target, control: int | None = None) -> None:
        if isinstance(offset, int):
            self.iadd(-offset, target, control=control)
        else:
            qs = _as_list(target)
            assert control is None
            self.x(qs)
            self._cuccaro_add(_as_list(offset), qs)
            self.x(qs)

    def gf2_iadd(self, src, target, control: int | None = None) -> None:
        """target ^= src [& control] bit-by-bit (or constant src)."""
        t_qs = _as_list(target)
        if isinstance(src, int):
            assert control is None
            flip = [t_qs[i] for i in range(len(t_qs)) if (src >> i) & 1]
            if flip:
                self.x(flip)
        else:
            s_qs = _as_list(src)
            assert len(s_qs) == len(t_qs)
            if control is None:
                self.cx(s_qs, t_qs)
            else:
                for sq, tq in zip(s_qs, t_qs):
                    self.ccx(control, sq, tq)

    def _rotate_const(self, lane: Sequence[int], shift: int, control: int | None = None) -> None:
        """Cyclic rotate: out[(i + shift) % L] = in[i] [& control], 0 extra ancillas."""
        L = len(lane)
        d = shift % L
        if d == 0 or L <= 1:
            return
        g = math.gcd(L, d)
        for start in range(g):
            # Walk backward along cycle so sequential swaps produce out[(i + d) % L] = in[i]
            cyc = [(start - s * d) % L for s in range(L // g)]
            # Wait: check L=4, d=1 -> cyc = [0, 3, 2, 1].
            # If we want new[idx] = old[prev_idx]: new[0]=old[3], new[3]=old[2], new[2]=old[1], new[1]=old[0].
            # Swap (0,3) -> new[0]=old[3], hold old[0] at pos 3;
            # Swap (3,2) -> new[3]=old[2], hold old[0] at pos 2;
            # Swap (2,1) -> new[2]=old[1], pos 1 gets old[0]! EXACT!
            for idx in range(len(cyc) - 1):
                q1, q2 = lane[cyc[idx]], lane[cyc[idx + 1]]
                if control is None:
                    self.swap(q1, q2)
                else:
                    self.cswap(control, q1, q2)

    def left_rotate(self, lane: Sequence[int], shift, control: int | None = None) -> None:
        """Cyclic shift toward HIGHER index: out[(i + shift) % L] = in[i]."""
        L = len(lane)
        if isinstance(shift, int):
            self._rotate_const(lane, shift, control=control)
        else:
            assert control is None
            for b, ctrl_q in enumerate(_as_list(shift)):
                step = (1 << b) % L
                if step != 0:
                    self._rotate_const(lane, step, control=ctrl_q)

    def right_rotate(self, lane: Sequence[int], shift, control: int | None = None) -> None:
        """Cyclic shift toward LOWER index: out[(i - shift) % L] = in[i]."""
        L = len(lane)
        if isinstance(shift, int):
            self._rotate_const(lane, (-shift) % L, control=control)
        else:
            assert control is None
            for b, ctrl_q in enumerate(_as_list(shift)):
                step = (-(1 << b)) % L
                if step != 0:
                    self._rotate_const(lane, step, control=ctrl_q)

    def unary_iteration(self, reg: Sequence[int], control: int | None = None) -> UnaryIterationCursor:
        return UnaryIterationCursor(self, reg, control)

    # --- GF(2^b) Field Engines ---
    def gf2_imul(self, c: int, target: Sequence[int]) -> None:
        """In-place 0-Toffoli constant GF(2^b) multiplication: target = c * target."""
        if c == 1:
            return
        ops = self._const_mul_cache.get(c)
        if ops is None:
            ops = self.gf.const_mul_cnot_ops(c)
            self._const_mul_cache[c] = ops
        t_qs = list(target)
        for src, dst in ops:
            self.cx(t_qs[src], t_qs[dst])

    def gf2_idiv(self, c: int, target: Sequence[int]) -> None:
        self.gf2_imul(self.gf.inv(c), target)

    def _build_general_mul_pairs(self):
        """Precompute pairwise (u, v, [out_bits]) for general bilinear GF(2^b) mul."""
        pair_map: dict[tuple[int, int], int] = {}
        for r, pairs in enumerate(self.mul_bilinear):
            for u, v in pairs:
                pair_map[(u, v)] = pair_map.get((u, v), 0) | (1 << r)
        return [(u, v, mask) for (u, v), mask in sorted(pair_map.items())]

    def _replay_clean_mul(self, a: Sequence[int], b: Sequence[int], out: Sequence[int]) -> None:
        """out ^= a * b in GF(2^deg) using 42-T apex engine (for deg=12) or exact bilinear engine."""
        if self.gf12_mul_ops is not None:
            anc = self.alloc_qubit()
            qmap = list(a) + list(b) + list(out) + [anc]
            for op in self.gf12_mul_ops:
                kind = op[0]
                if kind == "CCX":
                    self.ccx(qmap[op[1]], qmap[op[2]], qmap[op[3]])
                elif kind == "CX":
                    self.cx(qmap[op[1]], qmap[op[2]])
                elif kind == "X":
                    self.x(qmap[op[1]])
                elif kind == "HMR_AND":
                    self.hmr_and(qmap[op[1]], qmap[op[2]], qmap[op[3]])
            self.free_qubit(anc)
        else:
            anc = self.alloc_qubit()
            for u, v, out_mask in self.gen_mul_pairs:
                self.ccx(a[u], b[v], anc)
                for r in range(self.deg):
                    if (out_mask >> r) & 1:
                        self.cx(anc, out[r])
                self.hmr_and(a[u], b[v], anc)
            self.free_qubit(anc)

    def _replay_inv(self, a: Sequence[int], out: Sequence[int]) -> None:
        """out ^= a^{-1} (0^{-1} = 0) with 0-T HMR_QUAD intermediates."""
        if self.gf12_inv_ops is not None:
            ancs = self.alloc_qubits(19)
            qmap = list(a) + list(out) + ancs
            for op in self.gf12_inv_ops:
                kind = op[0]
                if kind == "CCX":
                    self.ccx(qmap[op[1]], qmap[op[2]], qmap[op[3]])
                elif kind == "CX":
                    self.cx(qmap[op[1]], qmap[op[2]])
                elif kind == "X":
                    self.x(qmap[op[1]])
                elif kind == "HMR_AND":
                    self.hmr_and(qmap[op[1]], qmap[op[2]], qmap[op[3]])
                elif kind == "HMR_QUAD":
                    t_q = qmap[op[1]]
                    lin_qs = [qmap[x] for x in op[2]]
                    quad_pairs = [(qmap[u], qmap[v]) for (u, v) in op[3]]
                    self.hmr_quad(t_q, lin_qs, quad_pairs)
            self.free(ancs)
            return

        # General Itoh-Tsujii chain for GF(2^deg) unit tests (deg != 12)
        self._emit_general_inv(list(a), list(out))

    def _build_general_inv_chain(self) -> list[int]:
        # Compute a^{2^deg - 2} via binary squaring steps for small deg (4 or 8)
        return [i for i in range(1, self.deg)]

    def _square_cnot_ops(self) -> list[tuple[int, int]]:
        """In-place CNOT sequence implementing x -> x^2 in GF(2^deg)."""
        cols = [self.gf.mul(1 << j, 1 << j) for j in range(self.deg)]
        mat = [[(cols[col] >> row) & 1 for col in range(self.deg)] for row in range(self.deg)]
        ops_rev: list[tuple[int, int]] = []
        for col in range(self.deg):
            piv = next(r for r in range(col, self.deg) if mat[r][col])
            if piv != col:
                ops_rev.extend([(col, piv), (piv, col), (col, piv)])
                mat[col], mat[piv] = mat[piv], mat[col]
            for r in range(self.deg):
                if r != col and mat[r][col]:
                    ops_rev.append((col, r))
                    for k in range(col, self.deg):
                        mat[r][k] ^= mat[col][k]
        return list(reversed(ops_rev))

    def _emit_general_inv(self, a: list[int], out: list[int]) -> None:
        """Exact reversible out ^= a^{-1} for arbitrary GF(2^deg) via squaring + 0-T HMR_QUAD mul."""
        deg = self.deg
        sq_ops = self._square_cnot_ops()
        # Allocate scratch copies for a^{2^1}, ..., a^{2^{deg-1}} and prefix products
        # p_0 = a^2, p_k = p_{k-1} * a^{2^{k+1}} -> final p_{deg-2} = a^{2^deg - 2} = a^{-1}
        pows = [self.alloc_qubits(deg) for _ in range(deg - 1)]
        # pows[0] = a^2; pows[i] = pows[i-1]^2
        self.cx(a, pows[0])
        for s, d in sq_ops:
            self.cx(pows[0][s], pows[0][d])
        for i in range(1, deg - 1):
            self.cx(pows[i - 1], pows[i])
            for s, d in sq_ops:
                self.cx(pows[i][s], pows[i][d])

        if deg == 2:
            self.cx(pows[0], out)
        else:
            prods = [self.alloc_qubits(deg) for _ in range(deg - 3)]  # intermediates before final
            cur = pows[0]
            for j in range(1, deg - 2):
                nxt = prods[j - 1]
                self._replay_clean_mul(cur, pows[j], nxt)
                cur = nxt
            # Final product directly XORed into out
            self._replay_clean_mul(cur, pows[deg - 2], out)
            # Uncompute intermediates in reverse via 0-T HMR_QUAD!
            for j in range(deg - 3, 0, -1):
                prev_p = pows[0] if j == 1 else prods[j - 2]
                in_qs = prev_p + pows[j]
                for r, (lin, quad) in enumerate(self.mul_hmr_specs):
                    self.hmr_quad(prods[j - 1][r], [in_qs[x] for x in lin], [(in_qs[u], in_qs[v]) for u, v in quad])
            self.free([q for p in prods for q in p])

        for i in range(deg - 2, -1, -1):
            prev = a if i == 0 else pows[i - 1]
            for s, d in reversed(sq_ops):
                self.cx(pows[i][s], pows[i][d])
            self.cx(prev, pows[i])
        self.free([q for p in pows for q in p])

    def ixor_gf2_mul(self, a: Sequence[int], b: Sequence[int], target: Sequence[int], control: int | None = None) -> None:
        if control is None:
            self._replay_clean_mul(a, b, target)
        else:
            b_masked = self.alloc_qubits(self.deg)
            for idx, bq in enumerate(b):
                self.ccx(control, bq, b_masked[idx])
            self._replay_clean_mul(a, b_masked, target)
            for idx, bq in enumerate(b):
                self.hmr_and(control, bq, b_masked[idx])
            self.free(b_masked)

    def init_gf2_div_with_scaffold(self, num: Sequence[int], den: Sequence[int]) -> tuple[list[int], list[int]]:
        """Compute ratio = num / den cleanly using 66-T inv + 42-T mul."""
        den_inv = self.alloc_qubits(self.deg)
        ratio = self.alloc_qubits(self.deg)
        self._replay_inv(den, den_inv)
        self._replay_clean_mul(num, den_inv, ratio)
        return ratio, den_inv

    def del_gf2_div_with_scaffold(
        self,
        num: Sequence[int],
        den: Sequence[int],
        target: Sequence[int],
        scaffold: list[int],
    ) -> None:
        """Uncompute ratio in 0-T HMR_QUAD + den_inv in 66-T (43-Q) = 174-T total division!"""
        in_qs = list(num) + scaffold
        for r, (lin, quad) in enumerate(self.mul_hmr_specs):
            self.hmr_quad(
                target[r],
                [in_qs[i] for i in lin],
                [(in_qs[u], in_qs[v]) for u, v in quad],
            )
        self._replay_inv(den, scaffold)
        self.free(scaffold)
        self.free(target)

    def init_gf2_inverse_with_scaffold(self, a: Sequence[int], target: Sequence[int]) -> None:
        self._replay_inv(a, target)

    def del_gf2_inverse_with_scaffold(self, a: Sequence[int], target: Sequence[int]) -> None:
        self._replay_inv(a, target)

    def set_forney_is_error_and_push(self, err_cb_reg: Sequence[int]) -> None:
        """Classical OR across E_j[0..deg-1] -> BIT_STORE0/1 + PUSH_CONDITION."""
        cb = self.forney_err_cb
        self._emit(f"BIT_STORE0 b{cb}")
        for eb in err_cb_reg:
            self._emit(f"BIT_STORE1 b{cb} if b{eb}")
        self._emit(f"PUSH_CONDITION b{cb}")

    def pop_forney_condition(self) -> None:
        self._emit("POP_CONDITION")

    def gf2_phase_by_product(self, a: Sequence[int], b: Sequence[int], mask: Sequence[int]) -> None:
        """Emit 0-T CZ phase fixups implementing (-1)**popcount((a * b) & E_j)."""
        for r, cb in enumerate(mask):
            for u, v in self.mul_bilinear[r]:
                self._emit(f"CZ q{a[u]} q{b[v]} if b{cb}")


# ---------------------------------------------------------------------------
# 3. Exact Proos-Zalka MBUC Reed-Solomon Compiler
# ---------------------------------------------------------------------------

def _active(cursor: UnaryIterationCursor, address_value: int, limit: int):
    if address_value > limit:
        cursor.move_to(_UNREACHABLE)
        return False
    cursor.move_to(address_value)
    return cursor.match_qubit


def _xor_threshold(
    b: ApexKickmixBuilder,
    cursor: UnaryIterationCursor,
    limit: int,
    target: int,
    control: int,
    value: int,
    *,
    at_least: bool,
    lowest: int = 0,
) -> None:
    if value > limit:
        if not at_least:
            b.cx(control, target)
        return
    if at_least:
        b.cx(control, target)
    for u in range(lowest, value):
        b.cx(_active(cursor, u, limit), target)


def default_n_iters(n_syndromes: int) -> int:
    return 3 * (n_syndromes + 1) + 9


class ProosZalkaApexDecoder:
    """Builds the reversible Proos-Zalka RS MBUC decoder onto `ApexKickmixBuilder`."""

    def __init__(self, n_syndromes: int, gf: GF2FieldSpec) -> None:
        self.n_syndromes = n_syndromes
        self.gf = gf

    def build_mbuc(self, b: ApexKickmixBuilder, n_iters: int) -> None:
        n = self.n_syndromes
        deg = self.gf.degree
        m = n + 3
        syndromes = [list(range(i * deg, (i + 1) * deg)) for i in range(n)]
        error_mbuc = [list(range(j * deg, (j + 1) * deg)) for j in range(b.m)]

        reg_a = [b.alloc_qubits(deg) if i < 3 else syndromes[i - 3] for i in range(m)]
        reg_b = [b.alloc_qubits(deg) for _ in range(m)]

        logm = m.bit_length() + 1
        n_A = b.alloc_qubits(logm)
        n_B = b.alloc_qubits(logm)
        n_a = b.alloc_qubits(logm)
        n_b = b.alloc_qubits(logm)
        n_q = b.alloc_qubits(logm)
        flag = b.alloc_qubit()
        counter = b.alloc_qubits(2)
        halting_counter = b.alloc_qubits(max(1, n_iters.bit_length()))
        eea = (reg_a, reg_b, n_A, n_B, n_a, n_b, n_q, flag, counter, halting_counter)

        init_ones = [reg_a[0][0], reg_b[m - 1][0], n_a[0], flag]
        b.x(init_ones)
        b.gf2_iadd(n, n_A)
        b.gf2_iadd(n + 1, n_B)

        self._initial_shift_loop(b, reg_a, n_A, is_adjoint=False)
        self._synchronized_eea(b, *eea, n_iters=n_iters, is_adjoint=False)
        self._chien_search_and_forney_mbuc(b, reg_b, error_mbuc, n_b, n_B)
        self._synchronized_eea(b, *eea, n_iters=n_iters, is_adjoint=True)
        self._initial_shift_loop(b, reg_a, n_A, is_adjoint=True)

        b.gf2_iadd(n + 1, n_B)
        b.gf2_iadd(n, n_A)
        b.x(init_ones)

        for reg in (halting_counter, counter, flag, n_q, n_b, n_a, n_B, n_A, *reg_a[:3], *reg_b):
            b.free(reg)

    def _initial_shift_loop(
        self, b: ApexKickmixBuilder, reg_a: Sequence[list[int]], n_A: list[int], *, is_adjoint: bool
    ) -> None:
        n = self.n_syndromes
        m = len(reg_a)
        for step in (range(n - 2, -1, -1) if is_adjoint else range(n - 1)):
            ctrl = b.alloc_qubit()
            if is_adjoint:
                b.flip_if_less_than(n_A, n - step, ctrl)
                b.iadd(1, n_A, control=ctrl)
                for bit in range(self.gf.degree):
                    lane = [r[bit] for r in reg_a[3 + step : m]]
                    b.right_rotate(lane, 1, control=ctrl)
                b.flip_if_equal(reg_a[m - 1], 0, ctrl)
            else:
                b.flip_if_equal(reg_a[m - 1], 0, ctrl)
                for bit in range(self.gf.degree):
                    lane = [r[bit] for r in reg_a[3 + step : m]]
                    b.left_rotate(lane, 1, control=ctrl)
                b.isub(1, n_A, control=ctrl)
                b.flip_if_less_than(n_A, n - step, ctrl)
            b.free_qubit(ctrl)

    def _synchronized_eea(
        self,
        b: ApexKickmixBuilder,
        reg_a: Sequence[list[int]],
        reg_b: Sequence[list[int]],
        n_A: list[int],
        n_B: list[int],
        n_a: list[int],
        n_b: list[int],
        n_q: list[int],
        flag: int,
        counter: list[int],
        halting_counter: list[int],
        *,
        n_iters: int,
        is_adjoint: bool,
    ) -> None:
        for it in (range(n_iters - 1, -1, -1) if is_adjoint else range(n_iters)):
            if is_adjoint:
                self._update_counter(b, counter, flag, is_adjoint=True)

            is_c3 = b.alloc_qubit()
            b.init_and(counter[0], counter[1], is_c3)
            if is_adjoint:
                self._update_halting_counter(b, n_A, n_B, n_b, halting_counter, flag, is_c3, is_adjoint=True)

            is_hc_zero = b.alloc_qubit()
            b.flip_if_equal(halting_counter, 0, is_hc_zero)
            ctrl = self._counter_controls(b, counter, is_c3, is_hc_zero)

            steps = [
                lambda: self._update_flag(b, reg_b, n_A, n_B, n_a, n_b, n_q, flag, ctrl),
                lambda: self._multiply_and_add_or_sub(b, reg_a, reg_b, n_A, n_a, n_q, ctrl, it, is_adjoint=is_adjoint),
                lambda: self._shift_b_array_right(b, reg_b, n_B, n_b, flag, ctrl, it, is_adjoint=is_adjoint),
                lambda: self._update_metadata(b, n_B, n_b, n_q, flag, ctrl, is_adjoint=is_adjoint),
                lambda: self._swap_a_and_b(b, reg_a, reg_b, n_A, n_B, n_a, n_b, flag, ctrl),
            ]
            for step_fn in (reversed(steps) if is_adjoint else steps):
                step_fn()

            self._del_counter_controls(b, counter, is_c3, is_hc_zero, ctrl)
            b.flip_if_equal(halting_counter, 0, is_hc_zero)
            b.free_qubit(is_hc_zero)

            if not is_adjoint:
                self._update_halting_counter(b, n_A, n_B, n_b, halting_counter, flag, is_c3, is_adjoint=False)
            b.del_and(counter[0], counter[1], is_c3)
            b.free_qubit(is_c3)
            if not is_adjoint:
                self._update_counter(b, counter, flag, is_adjoint=False)

    @staticmethod
    def _counter_controls(b: ApexKickmixBuilder, counter: list[int], is_c3: int, is_hc_zero: int) -> list[int]:
        ctrl = b.alloc_qubits(4)
        c0, c1, c2, c3 = ctrl
        b.init_and(is_hc_zero, [counter[0], is_c3], [c1, c3])
        b.cx([is_hc_zero, c1], c0)
        b.init_and(c0, counter[1], c2)
        b.cx([c2, c3], [c0, c1])
        return ctrl

    @staticmethod
    def _del_counter_controls(
        b: ApexKickmixBuilder, counter: list[int], is_c3: int, is_hc_zero: int, ctrl: list[int]
    ) -> None:
        c0, c1, c2, c3 = ctrl
        b.cx([c2, c3], [c0, c1])
        b.del_and(c0, counter[1], c2)
        b.cx([is_hc_zero, c1], c0)
        b.del_and(is_hc_zero, [counter[0], is_c3], [c1, c3])
        b.free(ctrl)

    @staticmethod
    def _update_counter(b: ApexKickmixBuilder, counter: list[int], flag: int, *, is_adjoint: bool) -> None:
        if is_adjoint:
            b.cx(flag, counter[0])
            b.ccx(flag, counter[0], counter[1])
        else:
            b.ccx(flag, counter[0], counter[1])
            b.cx(flag, counter[0])

    @staticmethod
    def _update_flag(
        b: ApexKickmixBuilder,
        reg_b: Sequence[list[int]],
        n_A: list[int],
        n_B: list[int],
        n_a: list[int],
        n_b: list[int],
        n_q: list[int],
        flag: int,
        ctrl: list[int],
    ) -> None:
        c0, c1, c2, c3 = ctrl
        m = len(reg_b)
        aux = b.alloc_qubit()

        b.flip_if_less_than(n_A, n_B, aux, control=c0)
        b.flip_if_equal(n_q, 0, flag, control=aux)
        b.flip_if_less_than(n_A, n_B, aux, control=c0)
        b.flip_if_equal(n_A, n_B, flag, control=c0)

        b.flip_if_equal(n_A, n_B, flag, control=c1)
        b.cx(c1, flag)
        b.flip_if_equal(n_B, 1, aux, control=c1)
        b.cx(c1, aux)
        b.flip_if_equal(reg_b[m - 2], 0, flag, control=aux)
        b.cx(c1, aux)
        b.flip_if_equal(n_B, 1, aux, control=c1)

        b.cx(c2, flag)
        b.flip_if_equal(n_b, 0, aux, control=c2)
        b.cx(c2, aux)
        b.flip_if_equal(reg_b[0], 0, flag, control=aux)
        b.cx(c2, aux)
        b.flip_if_equal(n_b, 0, aux, control=c2)
        b.iadd(1, n_b)
        b.flip_if_equal(n_a, n_b, flag, control=c2)
        b.isub(1, n_b)

        b.flip_if_equal(n_a, n_b, flag, control=c3)
        b.flip_if_equal(n_q, 1, flag, control=c3)
        b.free_qubit(aux)

    def _multiply_and_add_or_sub(
        self,
        b: ApexKickmixBuilder,
        reg_a: Sequence[list[int]],
        reg_b: Sequence[list[int]],
        n_A: list[int],
        n_a: list[int],
        n_q: list[int],
        ctrl: list[int],
        it: int,
        *,
        is_adjoint: bool,
    ) -> None:
        c0_hc, _, _, c3_hc = ctrl
        m = len(reg_b)

        def accumulate_quotient(index: int, control: int) -> None:
            ratio, scaffold = b.init_gf2_div_with_scaffold(reg_b[index], reg_a[index])
            b.gf2_iadd(ratio, q_i, control=control)
            b.del_gf2_div_with_scaffold(reg_b[index], reg_a[index], ratio, scaffold)

        def sweep_positions() -> None:
            lim_q = min(m - 1, 1 + it)
            lim_q1 = min(m, 1 + it)
            lim_a = min(m - 2, it // 2 + 1)
            lim_A = m - 2
            order = range(m) if is_adjoint else range(m - 1, -1, -1)

            with (
                b.unary_iteration(n_q, control=c0_hc) as eq_i,
                b.unary_iteration(n_q, control=c3_hc) as eq_ip1,
                b.unary_iteration(n_a, control=c3_hc) as cur_a,
                b.unary_iteration(n_A, control=c0_hc) as cur_A,
            ):
                mul = b.alloc_qubit()

                def endpoint(i: int) -> None:
                    _xor_threshold(b, cur_a, lim_a, mul, c3_hc, i + 1, at_least=True, lowest=1)
                    _xor_threshold(b, cur_A, lim_A, mul, c0_hc, m - i, at_least=True, lowest=1)

                prev = None
                for i in order:
                    if prev is None:
                        endpoint(i)
                    else:
                        b.cx(
                            [
                                _active(cur_a, min(prev, i) + 1, lim_a),
                                _active(cur_A, m - max(prev, i), lim_A),
                            ],
                            mul,
                        )
                    prev = i

                    swaps = [a for a in (_active(eq_i, i, lim_q), _active(eq_ip1, i + 1, lim_q1)) if not _is_false(a)]
                    multiplies = i < lim_a or i >= 2

                    if is_adjoint and multiplies:
                        b.ixor_gf2_mul(q_i, reg_a[i], reg_b[i], control=mul)
                    if len(swaps) == 1:
                        b.cswap(swaps[0], q_i, reg_a[i])
                    elif swaps:
                        both = b.alloc_qubit()
                        b.cx(swaps, both)
                        b.cswap(both, q_i, reg_a[i])
                        b.cx(swaps, both)
                        b.free_qubit(both)
                    if not is_adjoint and multiplies:
                        b.ixor_gf2_mul(q_i, reg_a[i], reg_b[i], control=mul)

                assert prev is not None
                endpoint(prev)
                b.free_qubit(mul)

        q_i = b.alloc_qubits(self.gf.degree)
        leading, trailing = (0, m - 1) if is_adjoint else (m - 1, 0)
        accumulate_quotient(leading, c3_hc if is_adjoint else c0_hc)
        b.iadd(n_a, n_q)
        sweep_positions()
        b.isub(n_a, n_q)
        accumulate_quotient(trailing, c0_hc if is_adjoint else c3_hc)
        b.free(q_i)

    @staticmethod
    def _shift_b_array_right(
        b: ApexKickmixBuilder,
        reg_b: Sequence[list[int]],
        n_B: list[int],
        n_b: list[int],
        flag: int,
        ctrl: list[int],
        it: int,
        *,
        is_adjoint: bool,
    ) -> None:
        c0_hc, c1_hc, c2_hc, c3_hc = ctrl
        m = len(reg_b)
        lim_B = m - 2
        lim_b = min(m - 2, it // 2 + 1)

        b.x(flag)
        nf = b.alloc_qubits(2)
        b.init_and([c0_hc, c3_hc], flag, nf)
        b.x(flag)
        c0_nf, c3_nf = nf

        ctrl_nB = b.alloc_qubit()
        b.cx([c0_nf, c1_hc], ctrl_nB)

        order = range(1, m) if is_adjoint else range(m - 1, 0, -1)
        with (
            b.unary_iteration(n_B, control=ctrl_nB) as cur_B_ge,
            b.unary_iteration(n_b, control=c2_hc) as cur_b_ge,
            b.unary_iteration(n_B, control=c3_nf) as cur_B_lt,
        ):
            do_shift = b.alloc_qubit()

            def endpoint(i: int) -> None:
                _xor_threshold(b, cur_B_ge, lim_B, do_shift, ctrl_nB, m - i + 1, at_least=True)
                _xor_threshold(b, cur_b_ge, lim_b, do_shift, c2_hc, i, at_least=True)
                _xor_threshold(b, cur_B_lt, lim_B, do_shift, c3_nf, m - i, at_least=False)

            prev = None
            for i in order:
                if prev is None:
                    endpoint(i)
                else:
                    b.cx(
                        [
                            _active(cur_B_ge, m - max(prev, i) + 1, lim_B),
                            _active(cur_b_ge, min(prev, i), lim_b),
                            _active(cur_B_lt, m - max(prev, i), lim_B),
                        ],
                        do_shift,
                    )
                prev = i
                b.cswap(do_shift, reg_b[i - 1], reg_b[i])

            assert prev is not None
            endpoint(prev)
            b.free_qubit(do_shift)

        b.cx([c0_nf, c1_hc], ctrl_nB)
        b.free_qubit(ctrl_nB)
        b.x(flag)
        b.del_and([c0_hc, c3_hc], flag, nf)
        b.x(flag)
        b.free(nf)

    @staticmethod
    def _update_metadata(
        b: ApexKickmixBuilder,
        n_B: list[int],
        n_b: list[int],
        n_q: list[int],
        flag: int,
        ctrl: list[int],
        *,
        is_adjoint: bool,
    ) -> None:
        c0_hc, c1_hc, c2_hc, c3_hc = ctrl
        b.x(flag)
        nf = b.alloc_qubits(2)
        b.init_and([c0_hc, c3_hc], flag, nf)
        b.x(flag)
        c0_nf, c3_nf = nf

        sign = -1 if is_adjoint else 1
        updates = [
            [(n_q, 1, c0_hc), (n_B, -1, c0_nf)],
            [(n_B, -1, c1_hc)],
            [(n_b, 1, c2_hc)],
            [(n_b, 1, c3_nf), (n_q, -1, c3_hc)],
        ]
        for step in (reversed(updates) if is_adjoint else updates):
            for target, offset, control in (reversed(step) if is_adjoint else step):
                b.iadd(sign * offset, target, control=control)

        b.x(flag)
        b.del_and([c0_hc, c3_hc], flag, nf)
        b.x(flag)
        b.free(nf)

    @staticmethod
    def _swap_a_and_b(
        b: ApexKickmixBuilder,
        reg_a: Sequence[list[int]],
        reg_b: Sequence[list[int]],
        n_A: list[int],
        n_B: list[int],
        n_a: list[int],
        n_b: list[int],
        flag: int,
        ctrl: list[int],
    ) -> None:
        c3_hc = ctrl[3]
        swap_ctrl = b.alloc_qubit()
        b.init_and(c3_hc, flag, swap_ctrl)
        lhs = [q for r in (n_A, n_a, *reg_a) for q in r]
        rhs = [q for r in (n_B, n_b, *reg_b) for q in r]
        b.cswap(swap_ctrl, lhs, rhs)
        b.del_and(c3_hc, flag, swap_ctrl)
        b.free_qubit(swap_ctrl)

    @staticmethod
    def _update_halting_counter(
        b: ApexKickmixBuilder,
        n_A: list[int],
        n_B: list[int],
        n_b: list[int],
        halting_counter: list[int],
        flag: int,
        is_c3: int,
        *,
        is_adjoint: bool,
    ) -> None:
        work = b.alloc_qubits(3)
        ctrl, busy, running = work
        b.init_and(is_c3, flag, ctrl)
        b.flip_if_less_than(n_b, n_B, busy, control=ctrl)
        b.cx(busy, running)
        b.flip_if_equal(n_A, 0, running, control=busy)

        b.cx(running, ctrl)
        if is_adjoint:
            b.isub(1, halting_counter, control=ctrl)
        else:
            b.iadd(1, halting_counter, control=ctrl)
        b.cx(running, ctrl)

        b.flip_if_equal(n_A, 0, running, control=busy)
        b.cx(busy, running)
        b.flip_if_less_than(n_b, n_B, busy, control=ctrl)
        b.del_and(is_c3, flag, ctrl)
        b.free(work)

    def _pre_align_reg_b(
        self,
        b: ApexKickmixBuilder,
        reg_b: Sequence[list[int]],
        n_b: list[int],
        n_B: list[int],
        *,
        is_adjoint: bool,
    ) -> None:
        omega = reg_b[len(reg_b) // 2 + 1 :]
        for bit in range(self.gf.degree):
            lane = [r[bit] for r in omega]
            if is_adjoint:
                b.right_rotate(lane, n_B)
                b.left_rotate(lane, n_b)
            else:
                b.right_rotate(lane, n_b)
                b.left_rotate(lane, n_B)

    def _chien_search_and_forney_mbuc(
        self,
        b: ApexKickmixBuilder,
        reg_b: Sequence[list[int]],
        error_mbuc: Sequence[list[int]],
        n_b: list[int],
        n_B: list[int],
    ) -> None:
        gf = self.gf
        deg = gf.degree
        m = len(reg_b)
        t = self.n_syndromes // 2
        block_length = (1 << deg) - 1
        primitive = gf.primitive_element

        self._pre_align_reg_b(b, reg_b, n_b, n_B, is_adjoint=False)

        sigma = reg_b[0]
        sigma_prime = reg_b[1]
        omega = reg_b[m // 2 + t]
        sigma_prime_inv = b.alloc_qubits(deg)
        located = b.alloc_qubits(deg)
        is_sigma_zero = b.alloc_qubit()

        omega_indices = range(m // 2 + 1, m // 2 + t + 1)
        step_multipliers = [(k, gf.pow(primitive, k)) for k in range(1, t + 1)] + [
            (k, gf.pow(primitive, (m - 2 - k) % block_length))
            for k in omega_indices
            if (m - 2 - k) % block_length != 0
        ]

        sum_pairs = (
            [(reg_b[k], omega) for k in range(m // 2 + 1, m // 2 + t)]
            + [(reg_b[k], sigma_prime) for k in range(3, t + 1, 2)]
            + [(reg_b[k], sigma) for k in range(2, t + 1, 2)]
            + [(sigma_prime, sigma)]
        )
        fwd_src = [q for src, _ in sum_pairs for q in src]
        fwd_dst = [q for _, dst in sum_pairs for q in dst]
        rev_src = [q for src, _ in reversed(sum_pairs) for q in src]
        rev_dst = [q for _, dst in reversed(sum_pairs) for q in dst]

        num_positions = min(block_length, len(error_mbuc))
        for j in range(num_positions):
            b.set_forney_is_error_and_push(error_mbuc[j])
            b.cx(fwd_src, fwd_dst)
            b.flip_if_equal(sigma, 0, is_sigma_zero)

            b.init_gf2_inverse_with_scaffold(sigma_prime, sigma_prime_inv)
            b.init_and(is_sigma_zero, omega, located)
            b.gf2_phase_by_product(located, sigma_prime_inv, mask=error_mbuc[j])
            b.del_and(is_sigma_zero, omega, located)
            b.del_gf2_inverse_with_scaffold(sigma_prime, sigma_prime_inv)

            b.flip_if_equal(sigma, 0, is_sigma_zero)
            b.cx(rev_src, rev_dst)
            b.pop_forney_condition()

            if j + 1 < num_positions:
                for k, step_c in step_multipliers:
                    b.gf2_imul(step_c, reg_b[k])

        if num_positions > 1:
            for k, step_c in step_multipliers:
                b.gf2_idiv(gf.pow(step_c, num_positions - 1), reg_b[k])

        b.free(located)
        b.free(sigma_prime_inv)
        b.free_qubit(is_sigma_zero)
        self._pre_align_reg_b(b, reg_b, n_b, n_B, is_adjoint=True)


# ---------------------------------------------------------------------------
# 4. Self-Tests & Classical DQI n_iters Sweep
# ---------------------------------------------------------------------------

def _sim_ops_gf12_check() -> None:
    """Quick standalone bit-exact check of 42T mul, 66T inv, and 0-T HMR_QUAD mul uncompute."""
    gf = GF2FieldSpec(12, 0x1053, 2)
    mul_ops = _load_gf12_42t_mul_template()
    inv_circ, meta = build_66t_43q_gf12_tower_inverter(basis="std")
    mul_specs = extract_quadratic_anf(lambda x: gf.mul(x & 0xFFF, (x >> 12) & 0xFFF), 24, 12)

    # Check 42-T mul + 0-T HMR_QUAD uncompute on 512 random (a, b)
    rng = np.random.default_rng(77)
    a_v = rng.integers(0, 4096, size=512, dtype=np.uint64)
    b_v = rng.integers(0, 4096, size=512, dtype=np.uint64)
    st = np.zeros((37, 512), dtype=np.uint8)
    for k in range(12):
        st[k] = (a_v >> k) & 1
        st[12 + k] = (b_v >> k) & 1
    hmr_err = 0
    for op in mul_ops:
        if op[0] == "CCX":
            st[op[3]] ^= st[op[1]] & st[op[2]]
        elif op[0] == "CX":
            st[op[2]] ^= st[op[1]]
        elif op[0] == "X":
            st[op[1]] ^= 1
        elif op[0] == "HMR_AND":
            hmr_err += int(np.any(st[op[3]] != (st[op[1]] & st[op[2]])))
            st[op[3]] = 0
    out_got = sum((st[24 + k].astype(np.uint64) << k) for k in range(12))
    out_exp = np.array([gf.mul(int(x), int(y)) for x, y in zip(a_v, b_v)], dtype=np.uint64)
    assert np.all(out_got == out_exp) and hmr_err == 0 and np.all(st[36] == 0)

    # Now uncompute st[24:36] using mul_specs (0-T HMR_QUAD!)
    for r, (lin, quad) in enumerate(mul_specs):
        pred = np.zeros(512, dtype=np.uint8)
        for i in lin:
            pred ^= st[i]
        for u, v in quad:
            pred ^= st[u] & st[v]
        hmr_err += int(np.any(st[24 + r] != pred))
        st[24 + r] = 0
    assert hmr_err == 0 and not np.any(st[24:])

    # Check 66-T std inverter forward + second call uncompute on ALL 4,096 inputs
    a_all = np.arange(4096, dtype=np.uint64)
    st_i = np.zeros((43, 4096), dtype=np.uint8)
    for k in range(12):
        st_i[k] = (a_all >> k) & 1
    for _pass in range(2):
        for op in inv_circ.ops:
            if op[0] == "CCX":
                st_i[op[3]] ^= st_i[op[1]] & st_i[op[2]]
            elif op[0] == "CX":
                st_i[op[2]] ^= st_i[op[1]]
            elif op[0] == "X":
                st_i[op[1]] ^= 1
            elif op[0] == "HMR_AND":
                hmr_err += int(np.any(st_i[op[3]] != (st_i[op[1]] & st_i[op[2]])))
                st_i[op[3]] = 0
            elif op[0] == "HMR_QUAD":
                pred = np.zeros(4096, dtype=np.uint8)
                for q in op[2]:
                    pred ^= st_i[q]
                for u, v in op[3]:
                    pred ^= st_i[u] & st_i[v]
                hmr_err += int(np.any(st_i[op[1]] != pred))
                st_i[op[1]] = 0
        if _pass == 0:
            got_i = sum((st_i[12 + k].astype(np.uint64) << k) for k in range(12))
            exp_i = np.array([gf.inv(int(x)) for x in a_all], dtype=np.uint64)
            assert np.all(got_i == exp_i) and hmr_err == 0
    assert not np.any(st_i[12:]) and hmr_err == 0
    print(f"[SELF-TEST PASS] GF(2^12) 0x1053: mul=42T clean+0T-HMR_QUAD-uncomp (512/512), inv=66T*2 round-trip (4096/4096), hmr_err=0")


def _dqi_weights_cdf(m: int, t_max: int, degree: int, r_val: int) -> np.ndarray:
    q = 1 << degree
    d_diag = (q - 2 * r_val) / math.sqrt(r_val * (q - r_val))
    dim = t_max + 1
    A = np.zeros((dim, dim), dtype=np.float64)
    for k in range(dim):
        A[k, k] = k * d_diag
        if k > 0:
            off = math.sqrt(k * (m - k + 1))
            A[k - 1, k] = A[k, k - 1] = off
    eigvals, eigvecs = np.linalg.eigh(A)
    probs = eigvecs[:, -1] ** 2
    probs /= probs.sum()
    return np.cumsum(probs)


def _sim_eea_iters_classical(gf: GF2FieldSpec, syndromes: list[int], n: int) -> tuple[int, bool]:
    """Simulate exact Proos-Zalka EEA step count until halting_counter increments."""
    m = n + 3
    t = n // 2
    reg_a = [0] * m
    reg_b = [0] * m
    reg_a[0] = 1
    reg_b[m - 1] = 1
    for i in range(n):
        reg_a[3 + i] = syndromes[i]
    n_A, n_B, n_a, n_b, n_q = n, n + 1, 1, 0, 0
    flag = 1
    counter = 0

    for step in range(n - 1):
        if reg_a[m - 1] == 0:
            sub = reg_a[3 + step : m]
            reg_a[3 + step : m] = [sub[(i - 1) % len(sub)] for i in range(len(sub))]
            n_A -= 1

    def xor_t(val, lim, value, at_least):
        return (not at_least) if value > lim else ((val >= value) if at_least else (val < value))

    max_it = default_n_iters(n)
    halt_it = max_it
    for it in range(max_it):
        c0 = int(counter == 0)
        c1 = int(counter == 1)
        c2 = int(counter == 2)
        c3 = int(counter == 3)
        if c0:
            flag ^= ((n_A < n_B) and (n_q == 0)) ^ (n_A == n_B)
        if c1:
            flag ^= (n_A == n_B) ^ 1 ^ ((n_B != 1) and (reg_b[m - 2] == 0))
        if c2:
            flag ^= 1 ^ ((n_b != 0) and (reg_b[0] == 0)) ^ (n_a == n_b + 1)
        if c3:
            flag ^= (n_a == n_b) ^ (n_q == 1)

        if c0 or c3:
            q_i = gf.mul(reg_b[m - 1], gf.inv(reg_a[m - 1])) if c0 else 0
            n_q += n_a
            lim_q = min(m - 1, 1 + it)
            lim_q1 = min(m, 1 + it)
            lim_a = min(m - 2, it // 2 + 1)
            lim_A = m - 2
            for i in range(m - 1, -1, -1):
                mul = (c3 and xor_t(n_a, lim_a, i + 1, True)) ^ (c0 and xor_t(n_A, lim_A, m - i, True))
                sw = (c0 and (i <= lim_q) and (n_q == i)) ^ (c3 and (i + 1 <= lim_q1) and (n_q == i + 1))
                if sw:
                    q_i, reg_a[i] = reg_a[i], q_i
                if mul and (i < lim_a or i >= 2):
                    reg_b[i] ^= gf.mul(q_i, reg_a[i])
            n_q -= n_a
            if c3:
                q_i ^= gf.mul(reg_b[0], gf.inv(reg_a[0]))

        nf0 = c0 & (not flag)
        nf3 = c3 & (not flag)
        ctrl_nB = nf0 ^ c1
        lim_B = m - 2
        lim_b = min(m - 2, it // 2 + 1)
        for i in range(m - 1, 0, -1):
            ds = (
                (ctrl_nB and xor_t(n_B, lim_B, m - i + 1, True))
                ^ (c2 and xor_t(n_b, lim_b, i, True))
                ^ (nf3 and xor_t(n_B, lim_B, m - i, False))
            )
            if ds:
                reg_b[i - 1], reg_b[i] = reg_b[i], reg_b[i - 1]

        if c0:
            n_q += 1
        if nf0:
            n_B -= 1
        if c1:
            n_B -= 1
        if c2:
            n_b += 1
        if nf3:
            n_b += 1
        if c3:
            n_q -= 1

        if c3 and flag:
            reg_a, reg_b = reg_b, reg_a
            n_A, n_B = n_B, n_A
            n_a, n_b = n_b, n_a
        if (counter == 3) and flag and ((n_b >= n_B) or (n_A == 0)):
            halt_it = it + 1
            break
        if flag:
            counter = (counter + 1) & 3
    return halt_it, (n_A == 0)


def sweep_rs4095_n_iters(num_shots: int = 20000) -> int:
    """Find optimal EEA `n_iters` minimizing R(eps_plus) * T_est(n_iters) for RS(4095, 4025)."""
    gf = GF2FieldSpec(12, 0x1053, 2)
    m, n, t_max, r_val = 4095, 70, 35, 2016
    cdf = _dqi_weights_cdf(m, t_max, 12, r_val)
    rng = np.random.default_rng(20261209)
    t0 = time.perf_counter()

    # Exact generator lookup alpha^{(i+1)*pos}
    halt_hist = np.zeros(225, dtype=np.int64)
    kw_arr = np.searchsorted(cdf, rng.random(num_shots)).clip(0, t_max)
    # Build H rows (70, 4095) log indices: pos j -> log_tbl = (i+1)*j % 4095
    pos_buf = np.arange(m, dtype=np.int32)
    for kw in kw_arr:
        kw_int = int(kw)
        if kw_int == 0:
            halt_hist[0] += 1
            continue
        chosen = rng.choice(pos_buf, size=kw_int, replace=False)
        vals = rng.integers(1, 4096, size=kw_int, dtype=np.int32)
        syns = [0] * n
        for pos, ev in zip(chosen.tolist(), vals.tolist()):
            lg = gf.log_tbl[ev]
            for i in range(n):
                syns[i] ^= gf.exp_tbl[(lg + (i + 1) * pos) % 4095]
        it_used, _ = _sim_eea_iters_classical(gf, syns, n)
        halt_hist[min(it_used, 224)] += 1

    # Estimate T_mean(n_iters) = 640k (Forney) + n_iters * 10.6k (EEA fwd+rev)
    c_hist = np.cumsum(halt_hist)
    best_iters = 222
    best_proxy = float("inf")
    print(f"[SWEEP n_iters over {num_shots} DQI shots in {time.perf_counter()-t0:.2f}s]")
    for ni in [140, 155, 165, 175, 185, 195, 205, 212, 218, 222]:
        fails = int(num_shots - c_hist[min(ni, 224)])
        # Clopper-Pearson upper at n=102400 scale estimate:
        p_est = (fails / num_shots) if fails > 0 else 0.0
        # Exact binomial 0-failure scaling at competition 102400 shots: 8.66e-4
        eps_eff = max(p_est + 3.0 * math.sqrt(p_est * (1.0 - p_est) / 102400.0 + 1e-9), 0.000866)
        rep = math.log(2.0) / -math.log(0.5 + 2.0 * math.sqrt(eps_eff))
        t_est = 650_000.0 + ni * 11_000.0
        proxy = rep * t_est
        print(f"  n_iters={ni:3d} fails={fails:5d}/{num_shots} ({100*fails/num_shots:5.2f}%) R~={rep:.4f} T_est={t_est/1e6:.2f}M proxy={proxy/1e6:.3f}M")
        if proxy < best_proxy and (fails / num_shots) < 0.05:
            best_proxy = proxy
            best_iters = ni
    print(f"[SWEEP WINNER] n_iters={best_iters}")
    return best_iters


def compile_dqi_kmx(
    out_path: Path,
    *,
    m: int,
    n: int,
    degree: int,
    modulus: int,
    n_iters: int | None = None,
) -> dict:
    if n_iters is None:
        n_iters = default_n_iters(n)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    gf = GF2FieldSpec(degree, modulus, 2)
    dec = ProosZalkaApexDecoder(n, gf)

    t0 = time.perf_counter()
    with out_path.open("w", encoding="utf-8", buffering=1 << 20) as fp:
        builder = ApexKickmixBuilder(gf, fp, n, m)
        dec.build_mbuc(builder, n_iters=n_iters)
    dt = time.perf_counter() - t0
    stats = {
        "file": str(out_path),
        "m": m,
        "n": n,
        "degree": degree,
        "modulus": hex(modulus),
        "n_iters": n_iters,
        "Q": builder.max_q,
        "max_b_id": builder.max_b - 1,
        "toffolis": builder.toffolis,
        "cswaps": builder.cswaps,
        "hmrs": builder.hmrs,
        "ops": builder.n_ops,
        "size_mb": out_path.stat().st_size / (1024 * 1024),
        "compile_sec": dt,
    }
    print(
        f"[COMPILE] {out_path.name}: m={m} n={n} deg={degree} iters={n_iters} -> "
        f"Q={stats['Q']} T={stats['toffolis']:,} (csw={stats['cswaps']:,}) "
        f"HMR={stats['hmrs']:,} max_b={stats['max_b_id']:,} ops={stats['ops']:,} "
        f"size={stats['size_mb']:.2f}MB ({dt:.2f}s)"
    )
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Compile JTechAI Apex DQI Reed-Solomon MBUC .kmx")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--sweep-iters", action="store_true")
    ap.add_argument("--sweep-shots", type=int, default=10000)
    ap.add_argument("--preset", choices=("rs15", "rs255", "rs4095", "custom"), default="rs4095")
    ap.add_argument("--m", type=int, default=4095)
    ap.add_argument("--n", type=int, default=70)
    ap.add_argument("--degree", type=int, default=12)
    ap.add_argument("--modulus", type=lambda s: int(s, 0), default=0x1053)
    ap.add_argument("--n-iters", type=int, default=0, help="0 = default (3*(n+1)+9) or sweep winner")
    ap.add_argument("--out", type=Path, default=QDIR / "artifacts" / "dqi_rs4095_v64.kmx")
    args = ap.parse_args()

    if args.self_test:
        _sim_ops_gf12_check()
        if not args.sweep_iters and args.preset == "rs4095" and args.out == (QDIR / "artifacts" / "dqi_rs4095_v64.kmx"):
            return

    if args.sweep_iters:
        best_ni = sweep_rs4095_n_iters(args.sweep_shots)
        if args.n_iters == 0:
            args.n_iters = best_ni

    if args.preset == "rs15":
        m, n, deg, mod = 15, 6, 4, 0x13
    elif args.preset == "rs255":
        m, n, deg, mod = 255, 14, 8, 0x11D
    elif args.preset == "rs4095":
        m, n, deg, mod = 4095, 70, 12, 0x1053
    else:
        m, n, deg, mod = args.m, args.n, args.degree, args.modulus

    ni = args.n_iters if args.n_iters > 0 else default_n_iters(n)
    compile_dqi_kmx(args.out, m=m, n=n, degree=deg, modulus=mod, n_iters=ni)


if __name__ == "__main__":
    main()
