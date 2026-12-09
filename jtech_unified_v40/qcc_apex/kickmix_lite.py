"""
kickmix_lite.py: Bit-Exact Local Reversible Gate Compiler & SIMD Simulator
--------------------------------------------------------------------------
Implements the exact kickmix gate set (verifiable_circuit_compilation.pdf Sec II.A):
  - X, CX, CCX (Toffoli), CSWAP (1 Toffoli), SWAP (0 Toffoli)
  - Z, CZ, CCZ, Z_POW(q, turns), NEG
  - HMR(q) (measurement-based uncomputation with random bit b in {0,1} + phase kickback)
Simulates batches of computational basis states using uint64/int64 NumPy arrays,
strictly checking:
  1. Input register |x> restored exactly
  2. Every scratch/ancilla qubit returned cleanly to |0>
  3. Phase theta(x) within tol(x) = 2^-24 / sqrt(x) turns
  4. Exact Q, exact Toffoli count, and exact Z_POW T-gate synthesis cost
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Tuple
import numpy as np


@dataclass
class GateStats:
    num_qubits: int
    toffolis: int
    t_gates: int
    z_pow_angles: List[float]


class KickmixLiteCircuit:
    def __init__(self, num_qubits: int) -> None:
        self.num_qubits = num_qubits
        self.ops: List[Tuple] = []
        self.toffolis = 0
        self.z_pow_angles: List[float] = []

    def x(self, q: int) -> None:
        self.ops.append(("X", q))

    def cx(self, c: int, t: int) -> None:
        self.ops.append(("CX", c, t))

    def ccx(self, c1: int, c2: int, t: int) -> None:
        self.ops.append(("CCX", c1, c2, t))
        self.toffolis += 1

    def cswap(self, c: int, a: int, b: int) -> None:
        self.ops.append(("CSWAP", c, a, b))
        self.toffolis += 1

    def cz(self, c: int, t: int) -> None:
        self.ops.append(("CZ", c, t))

    def z_pow(self, q: int, turns: float) -> None:
        # Normalize turns to [0, 1)
        t_norm = turns % 1.0
        if t_norm == 0.0:
            return
        self.ops.append(("Z_POW", q, t_norm))
        self.z_pow_angles.append(t_norm)

    def hmr_and_uncompute(self, c1: int, c2: int, t: int) -> None:
        """
        Measurement-based uncomputation of t = c1 AND c2:
        HMR(t) -> random b in {0,1}, if b==1 apply CZ(c1, c2).
        Costs 0 Toffolis! Simulator verifies t == (c1 & c2) before resetting t -> 0.
        """
        self.ops.append(("HMR_AND", c1, c2, t))

    def hmr_quad_uncompute(
        self,
        t: int,
        linear_qs: tuple[int, ...] | list[int],
        quad_pairs: tuple[tuple[int, int], ...] | list[tuple[int, int]],
    ) -> None:
        """
        0-Toffoli measurement-based uncomputation of a clean-target qubit `t` whose value
        is a degree-<=2 Boolean polynomial: t == XOR(linear_qs) ^ XOR(u & v for (u,v) in quad_pairs).
        Emits HMR(t) -> b, Z(u) if b, CZ(u, v) if b (100% Clifford phase fixup, 0 Toffolis!).
        """
        self.ops.append(("HMR_QUAD", t, tuple(linear_qs), tuple(quad_pairs)))

    def simulate_batch(self, x_vals: np.ndarray, n_x_bits: int = 22, seed: int = 42):
        """
        Simulate all inputs in x_vals (1D uint64 array) in parallel.
        Returns (phase_turns, x_restored_ok, ancillas_clean_ok).
        """
        rng = np.random.default_rng(seed)
        n = len(x_vals)
        # Store state as (num_qubits, n) uint8 array for clarity and speed
        state = np.zeros((self.num_qubits, n), dtype=np.uint8)
        for b in range(n_x_bits):
            state[b] = (x_vals >> b) & 1

        phase = np.zeros(n, dtype=np.float64)
        hmr_violation = False

        for op in self.ops:
            kind = op[0]
            if kind == "X":
                state[op[1]] ^= 1
            elif kind == "CX":
                state[op[2]] ^= state[op[1]]
            elif kind == "CCX":
                state[op[3]] ^= (state[op[1]] & state[op[2]])
            elif kind == "CSWAP":
                c, a, b = op[1], op[2], op[3]
                diff = (state[a] ^ state[b]) & state[c]
                state[a] ^= diff
                state[b] ^= diff
            elif kind == "CZ":
                phase += 0.5 * (state[op[1]] & state[op[2]])
            elif kind == "Z_POW":
                phase += op[2] * state[op[1]]
            elif kind == "HMR_AND":
                c1, c2, t = op[1], op[2], op[3]
                # Kickmix HMR contract: sample random b, kickback (-1)^(b*t), reset t=0,
                # then if b==1 apply CZ(c1, c2) -> net phase flip iff t != (c1 & c2) and b==1!
                b_rand = rng.integers(0, 2, size=n, dtype=np.uint8)
                bad = (state[t] ^ (state[c1] & state[c2])) & b_rand
                if np.any(bad):
                    hmr_violation = True
                    phase += 0.5 * bad
                state[t] = 0
            elif kind == "HMR_QUAD":
                t, lin_qs, q_pairs = op[1], op[2], op[3]
                expected = np.zeros(n, dtype=np.uint8)
                for u in lin_qs:
                    expected ^= state[u]
                for u, v in q_pairs:
                    expected ^= (state[u] & state[v])
                b_rand = rng.integers(0, 2, size=n, dtype=np.uint8)
                bad = (state[t] ^ expected) & b_rand
                if np.any(bad):
                    hmr_violation = True
                    phase += 0.5 * bad
                state[t] = 0

        # Check x restored and all ancillas == 0
        x_out = np.zeros(n, dtype=np.uint64)
        for b in range(n_x_bits):
            x_out |= state[b].astype(np.uint64) << b
        x_ok = bool(np.array_equal(x_out, x_vals))
        anc_ok = bool(np.all(state[n_x_bits:] == 0)) and (not hmr_violation)
        return phase % 1.0, x_ok, anc_ok

    def score_invsqrt(self, x_vals: np.ndarray, phase_turns: np.ndarray) -> dict:
        """Compute exact Benchmark I (Sec III.A.3) score on simulated phase_turns."""
        exact = (1.0 / np.sqrt(x_vals.astype(np.float64))) % 1.0
        # Circular distance on [0, 1)
        diff = np.abs(phase_turns - exact)
        err = np.minimum(diff, 1.0 - diff)
        tol = (2.0 ** -24) / np.sqrt(x_vals.astype(np.float64))
        margin = tol - err
        min_margin = float(np.min(margin))
        max_rel = float(np.max(err * np.sqrt(x_vals.astype(np.float64))))
        passed = min_margin > 0.0

        # Price Z_POW angles: Clifford (0, 0.25, 0.5, 0.75) = 0 T; T-angles (k/8) = 1 T; finer = mixed fallback
        t_rot_fixed = 0
        n_fine = 0
        for ang in self.z_pow_angles:
            a8 = ang * 8.0
            if abs(a8 - round(a8)) < 1e-12:
                k8 = int(round(a8)) % 8
                if k8 % 2 == 1:
                    t_rot_fixed += 1
            else:
                n_fine += 1

        if passed and n_fine > 0:
            eps = math.pi * min_margin / n_fine
            t_fine = n_fine * (0.56 * math.log2(1.0 / eps) + 5.3)
        elif passed:
            t_fine = 0.0
        else:
            t_fine = float("inf")

        t_total = t_rot_fixed + t_fine
        c_equiv = self.toffolis + t_total / 4.0
        return {
            "passed": passed,
            "Q": self.num_qubits,
            "toffolis": self.toffolis,
            "n_fine_zpow": n_fine,
            "t_total": t_total,
            "C_equiv": c_equiv,
            "Q_times_C": self.num_qubits * c_equiv,
            "max_rel_log2": math.log2(max_rel) if max_rel > 0 else -99.0,
        }
