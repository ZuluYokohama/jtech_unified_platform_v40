"""
Native .kmx Exporter for kickmix_lite Circuits & dfthcsos ANGLE_k Oracles
-------------------------------------------------------------------------
Matches the exact register and syntax rules verified in uploaded `circuits.py`:
  - Named registers: `selection` (ceil(log2(N+R*B)) qubits), `word_0`..`word_{J-1}` (brot qubits)
  - No Z_POW in dfthcsos ANGLE_k circuits (phases must be multiples of pi)
  - Z_POW q<i> <half turns> in invsqrt circuits
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List
from kickmix_lite import KickmixLiteCircuit


def export_kmx(
    circ: KickmixLiteCircuit,
    registers: Dict[str, List[int]],
    out_path: str | Path,
    forbid_zpow: bool = False,
) -> Path:
    """
    Serialize a KickmixLiteCircuit to kickmix .kmx text format with named registers.
    """
    lines: List[str] = []
    for r_idx, (name, q_ids) in enumerate(registers.items()):
        lines.append(f'REGISTER r{r_idx} "{name}"')
        for q in q_ids:
            lines.append(f"APPEND_TO_REGISTER q{q} r{r_idx}")

    c_idx = 0
    for op in circ.ops:
        kind = op[0]
        if kind == "X":
            lines.append(f"X q{op[1]}")
        elif kind == "CX":
            lines.append(f"CX q{op[1]} q{op[2]}")
        elif kind == "CCX":
            lines.append(f"CCX q{op[1]} q{op[2]} q{op[3]}")
        elif kind == "CSWAP":
            lines.append(f"CSWAP q{op[1]} q{op[2]} q{op[3]}")
        elif kind == "CZ":
            lines.append(f"CZ q{op[1]} q{op[2]}")
        elif kind == "Z_POW":
            if forbid_zpow:
                raise ValueError("Z_POW is forbidden in dfthcsos ANGLE_k circuits (circuits.py)")
            half_turns = 2.0 * op[2]
            lines.append(f"Z_POW q{op[1]} {half_turns:.17g}")
        elif kind == "HMR_AND":
            c1, c2, t = op[1], op[2], op[3]
            lines.append(f"HMR q{t} b{c_idx}")
            lines.append(f"CZ q{c1} q{c2} if b{c_idx}")
            c_idx += 1
        elif kind == "R":
            lines.append(f"R q{op[1]}")
        elif kind == "HMR_QUAD":
            t, lin_qs, q_pairs = op[1], op[2], op[3]
            lines.append(f"HMR q{t} b{c_idx}")
            for u in lin_qs:
                lines.append(f"Z q{u} if b{c_idx}")
            for u, v in q_pairs:
                lines.append(f"CZ q{u} q{v} if b{c_idx}")
            c_idx += 1
        elif kind == "HMR_QROM":
            addr, targets, tables, hi_bits = op[1], op[2], op[3], op[4]
            m = len(addr)
            if m < 1:
                raise ValueError("HMR_QROM requires at least 1 address qubit")

            # Step A: Measure target registers and record classical mask callbacks
            meas_list = []
            for reg, tbl in zip(targets, tables):
                for bit_i, tq in enumerate(reg):
                    lines.append(f"HMR q{tq} b{c_idx}")
                    meas_list.append((c_idx, tbl, bit_i))
                    c_idx += 1

            # Step B: Measured target qubits are now |0> scratch ancillas
            scratch: List[int] = []
            seen_scratch = set()
            addr_set = set(addr)
            for reg in targets:
                for tq in reg:
                    if tq in addr_set:
                        raise ValueError(f"HMR_QROM target q{tq} overlaps address {addr}")
                    if tq not in seen_scratch:
                        seen_scratch.add(tq)
                        scratch.append(tq)

            # Step C: Pick largest hi_split <= min(hi_bits, m - 1) that fits in scratch
            h_sel = -1
            for h_cand in range(min(max(int(hi_bits), 0), m - 1), -1, -1):
                l_cand = m - h_cand
                needed = ((1 << h_cand) + max(0, l_cand - 1)) if h_cand >= 1 else max(0, m - 1)
                if needed <= len(scratch):
                    h_sel = h_cand
                    break
            if h_sel < 0:
                raise ValueError(
                    f"HMR_QROM insufficient target scratch ({len(scratch)}) for m={m} address bits"
                )

            l_sel = m - h_sel
            addr_lo = addr[:l_sel]
            addr_hi = addr[l_sel:]
            n_hi = 1 << h_sel
            h_onehot = scratch[:n_hi] if h_sel >= 1 else []
            lo_tree = scratch[n_hi:] if h_sel >= 1 else scratch

            # Step D: Compute 1-hot H[0..2^h-1] over addr_hi
            if h_sel >= 1:
                b0 = addr_hi[h_sel - 1]
                s0 = 1 << (h_sel - 1)
                lines.append(f"X q{h_onehot[0]}")
                lines.append(f"CX q{b0} q{h_onehot[0]}")
                lines.append(f"CX q{b0} q{h_onehot[s0]}")
                for lvl in range(1, h_sel):
                    b_cur = addr_hi[h_sel - 1 - lvl]
                    step = 1 << (h_sel - 1 - lvl)
                    for j in range(1 << lvl):
                        p_idx = j * (2 * step)
                        lines.append(f"CCX q{h_onehot[p_idx]} q{b_cur} q{h_onehot[p_idx + step]}")
                        lines.append(f"CX q{h_onehot[p_idx + step]} q{h_onehot[p_idx]}")

            # Step E: Unary-iterate addr_lo and apply CZ / Z phase fixups
            def emit_leaf(lo_val: int, lo_leaf: int) -> None:
                if h_sel >= 1:
                    for hi_val in range(n_hi):
                        full_addr = (hi_val << l_sel) | lo_val
                        h_q = h_onehot[hi_val]
                        for cb, tbl, bit_i in meas_list:
                            if (int(tbl[full_addr]) >> bit_i) & 1:
                                lines.append(f"CZ q{h_q} q{lo_leaf} if b{cb}")
                else:
                    for cb, tbl, bit_i in meas_list:
                        if (int(tbl[lo_val]) >> bit_i) & 1:
                            lines.append(f"Z q{lo_leaf} if b{cb}")

            def recurse_lo(level: int, prefix_val: int, ctrl_q: int | None) -> None:
                nonlocal c_idx
                if l_sel == 1:
                    q0 = addr_lo[0]
                    lines.append(f"X q{q0}")
                    emit_leaf(0, q0)
                    lines.append(f"X q{q0}")
                    emit_leaf(1, q0)
                    return
                bit_pos = l_sel - 1 - level
                q_bit = addr_lo[bit_pos]
                if level == 0:
                    lines.append(f"X q{q_bit}")
                    recurse_lo(1, 0, q_bit)
                    lines.append(f"X q{q_bit}")
                    recurse_lo(1, 1 << bit_pos, q_bit)
                    return
                node = lo_tree[level - 1]
                lines.append(f"X q{q_bit}")
                lines.append(f"CCX q{ctrl_q} q{q_bit} q{node}")
                lines.append(f"X q{q_bit}")
                if level == l_sel - 1:
                    emit_leaf(prefix_val, node)
                    lines.append(f"CX q{ctrl_q} q{node}")
                    emit_leaf(prefix_val | 1, node)
                else:
                    recurse_lo(level + 1, prefix_val, node)
                    lines.append(f"CX q{ctrl_q} q{node}")
                    recurse_lo(level + 1, prefix_val | (1 << bit_pos), node)
                lines.append(f"HMR q{node} b{c_idx}")
                lines.append(f"CZ q{ctrl_q} q{q_bit} if b{c_idx}")
                c_idx += 1

            recurse_lo(0, 0, None)

            # Step F: Reverse-uncompute 1-hot H with 0 CCX
            if h_sel >= 1:
                for lvl in range(h_sel - 1, 0, -1):
                    b_cur = addr_hi[h_sel - 1 - lvl]
                    step = 1 << (h_sel - 1 - lvl)
                    for j in range(1 << lvl):
                        p_idx = j * (2 * step)
                        lines.append(f"CX q{h_onehot[p_idx + step]} q{h_onehot[p_idx]}")
                        lines.append(f"HMR q{h_onehot[p_idx + step]} b{c_idx}")
                        lines.append(f"CZ q{h_onehot[p_idx]} q{b_cur} if b{c_idx}")
                        c_idx += 1
                b0 = addr_hi[h_sel - 1]
                s0 = 1 << (h_sel - 1)
                lines.append(f"CX q{b0} q{h_onehot[s0]}")
                lines.append(f"CX q{b0} q{h_onehot[0]}")
                lines.append(f"X q{h_onehot[0]}")
        else:
            raise ValueError(f"Unsupported op kind in kmx_exporter: {kind}")

    out = Path(out_path)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    from compile_invsqrt_v2 import build_optimized_invsqrt
    circ = build_optimized_invsqrt(k_prefix=7, c_frac=28, drop_phase_lsbs=2)
    out = export_kmx(circ, {"x": list(range(22))}, "invsqrt_v2_135q.kmx", forbid_zpow=False)
    print(f"Exported {out} ({out.stat().st_size:,} bytes, Q={circ.num_qubits}, T={circ.toffolis})")
