#!/usr/bin/env python3
"""
qcg_topo_compiler_v2.py — JTechAI v37 Synthesis-Op Optimizer & SSA Register Colorer
------------------------------------------------------------------------------------
Extends `qcg_topo_compiler.py` with sound, input-independent synthesis-op passes:
  1. `optimize_synthesis_ops(circ)`:
       - Commutation-aware peephole cancellation of self-inverse gates (`X-X`, `CX-CX`,
         `CZ-CZ`, `CSWAP-CSWAP`, `CCX-CCX`) across disjoint & algebraically commuting ops.
       - Phase-polynomial `Z_POW` fusion (`Z_POW(q, a) + Z_POW(q, b) -> Z_POW(q, (a+b)%1)`)
         and zero-angle pruning (`|a % 1| < 1e-12`).
  2. `compile_and_color_v37(circ, pinned_qubits)`:
       - Runs `optimize_synthesis_ops` -> `static_ssa_color_circuit` -> `optimize_synthesis_ops`
         fixed-point pass, reporting exact gate, Toffoli, Z_POW, and qubit reductions.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
import numpy as np

QDIR = Path(__file__).resolve().parent
if str(QDIR) not in sys.path:
    sys.path.insert(0, str(QDIR))

from kickmix_lite import KickmixLiteCircuit
from compile_invsqrt_v4_hmr_qrom import KickmixLiteHMRQROM
from qcg_topo_compiler import op_qubits, static_ssa_color_circuit


def ops_commute(a: tuple, b: tuple) -> bool:
    """Exact sufficient condition for two KickmixLite ops to commute."""
    qa = set(op_qubits(a))
    qb = set(op_qubits(b))
    if not (qa & qb):
        return True
    ka, kb = a[0], b[0]
    # Diagonal ops (Z_POW, CZ) commute with each other and with control wires of CX/CCX/CSWAP
    if ka in ("Z_POW", "CZ") and kb in ("Z_POW", "CZ"):
        return True
    if ka == "Z_POW":
        q = a[1]
        if kb == "CX" and q == b[1]:
            return True
        if kb == "CCX" and q in (b[1], b[2]):
            return True
        if kb == "CSWAP" and q == b[1]:
            return True
    if kb == "Z_POW":
        return ops_commute(b, a)
    # Two CNOTs commute iff neither's target is the other's control
    if ka == "CX" and kb == "CX":
        return (a[2] != b[1]) and (b[2] != a[1])
    # X on target of CX commutes with CX
    if ka == "X" and kb == "CX" and a[1] == b[2]:
        return True
    if kb == "X" and ka == "CX" and b[1] == a[2]:
        return True
    return False


def optimize_synthesis_ops(circ: KickmixLiteCircuit, window: int = 16) -> tuple[KickmixLiteHMRQROM, dict]:
    """
    Sound commutation-aware peephole synthesis-op optimizer:
      - Cancels identical self-inverse ops (X, CX, CZ, CCX, CSWAP) within a commuting lookback window.
      - Fuses commuting Z_POW rotations on the same qubit and drops 0-angle rotations.
    """
    t0 = time.perf_counter()
    ops: list[tuple] = []
    cancelled = 0
    fused_zpow = 0

    for op in circ.ops:
        k = op[0]
        if k == "Z_POW":
            ang = op[2] % 1.0
            if abs(ang) < 1e-16 or abs(ang - 1.0) < 1e-16:
                fused_zpow += 1
                continue
            op = ("Z_POW", op[1], ang)

        # Scan backward within commuting window for cancellation or Z_POW fusion
        merged = False
        lo_idx = max(0, len(ops) - window)
        for idx in range(len(ops) - 1, lo_idx - 1, -1):
            prev = ops[idx]
            if k in ("X", "CX", "CZ", "CCX", "CSWAP") and prev == op:
                del ops[idx]
                cancelled += 2
                merged = True
                break
            if k == "Z_POW" and prev[0] == "Z_POW" and prev[1] == op[1]:
                new_ang = (prev[2] + op[2]) % 1.0
                if abs(new_ang) < 1e-16 or abs(new_ang - 1.0) < 1e-16:
                    del ops[idx]
                else:
                    ops[idx] = ("Z_POW", op[1], new_ang)
                fused_zpow += 1
                merged = True
                break
            if not ops_commute(prev, op):
                break
        if not merged:
            ops.append(op)

    out = KickmixLiteHMRQROM(num_qubits=circ.num_qubits)
    for op in ops:
        k = op[0]
        if k == "X": out.x(op[1])
        elif k == "CX": out.cx(op[1], op[2])
        elif k == "CZ": out.cz(op[1], op[2])
        elif k == "CCX": out.ccx(op[1], op[2], op[3])
        elif k == "CSWAP": out.cswap(op[1], op[2], op[3])
        elif k == "Z_POW": out.z_pow(op[1], op[2])
        elif k == "HMR_AND": out.hmr_and_uncompute(op[1], op[2], op[3])
        elif k == "HMR_QUAD": out.hmr_quad_uncompute(op[1], op[2], op[3])
        elif k == "HMR_QROM": out.hmr_qrom_uncompute(op[1], op[2], op[3], hi_bits=op[4])
        elif k == "R": out.ops.append(op)
        else:
            out.ops.append(op)

    meta = {
        "ops_before": len(circ.ops),
        "ops_after": len(out.ops),
        "cancelled_ops": cancelled,
        "fused_zpow": fused_zpow,
        "t_before": circ.toffolis,
        "t_after": out.toffolis,
        "ms": (time.perf_counter() - t0) * 1e3,
    }
    return out, meta


def compile_and_color_v37(
    circ: KickmixLiteCircuit, pinned_qubits: list[int], window: int = 16
) -> tuple[KickmixLiteHMRQROM, dict]:
    c1, m1 = optimize_synthesis_ops(circ, window=window)
    c2, m_ssa = static_ssa_color_circuit(c1, pinned_qubits=pinned_qubits)
    c3, m2 = optimize_synthesis_ops(c2, window=window)
    return c3, {
        "q_before": circ.num_qubits,
        "q_after": c3.num_qubits,
        "ops_before": len(circ.ops),
        "ops_after": len(c3.ops),
        "cancelled_ops": m1["cancelled_ops"] + m2["cancelled_ops"],
        "fused_zpow": m1["fused_zpow"] + m2["fused_zpow"],
        "t_before": circ.toffolis,
        "t_after": c3.toffolis,
        "ssa_intervals": m_ssa.get("ssa_intervals", 0),
    }


def main() -> None:
    from dqi_gf12_132t_tower_inv import build_42t_37q_gf12_multiplier, build_132t_43q_gf12_tower_inverter
    from dqi_gf12_42t_sota import find_irred_quartic_over_gf8
    from kmx_exporter import export_kmx

    c_irred, _, _ = find_irred_quartic_over_gf8()
    for name, raw, pinned, kmx_name, regs in [
        (
            "DQI GF12 Mul 42T/37Q",
            build_42t_37q_gf12_multiplier(c_irred),
            list(range(36)),
            "gf12_mul_42t_37q.kmx",
            {"a": list(range(12)), "b": list(range(12, 24)), "out": list(range(24, 36))},
        ),
        (
            "DQI GF12 Inv 132T/43Q",
            build_132t_43q_gf12_tower_inverter("tower34")[0],
            list(range(24)),
            "gf12_inv_132t_43q.kmx",
            {"a": list(range(12)), "out": list(range(12, 24))},
        ),
    ]:
        opt, meta = compile_and_color_v37(raw, pinned_qubits=pinned, window=24)
        export_kmx(opt, regs, QDIR / kmx_name, forbid_zpow=True)
        print(
            f"[QCG v2] {name:24s} | Q: {meta['q_before']}->{meta['q_after']} | "
            f"ops: {meta['ops_before']}->{meta['ops_after']} (-{meta['cancelled_ops']} cancelled) | "
            f"T: {meta['t_before']}->{meta['t_after']}"
        )


if __name__ == "__main__":
    main()
