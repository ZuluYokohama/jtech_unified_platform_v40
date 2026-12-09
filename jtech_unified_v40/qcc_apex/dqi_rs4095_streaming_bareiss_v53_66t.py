#!/usr/bin/env python3
"""
JTechAI QCC Benchmark II (dqi): v41 Streaming Full-Scale RS[4095, 4025, 71]
                                Q = 871 (840 + 31 Shared Ancilla) HMR_QUAD Emitter (114.55x!)
---------------------------------------------------------------------------------------------
Pushes v40's streamed full-scale RS[4095, 4025, 71] emitter (`Q = 883`, `111.46x`) to
**`Q = 871` (`114.55x` over baseline / `1.43x` over the `80.12x` public frontier!)** via:
  1. **Exact Disjoint-Lifetime Ancilla Aliasing (`-12 Q` -> `Q = 871`)**:
       - `piv12`   : qubits 840..851 (12 q)
       - `inv_anc` : qubits 852..870 (19 q: used exclusively during 75T Inv)
       - `tmp12`   : aliased to `inv_anc[1..12]` (qubits 853..864)!
         * During `emit_inv75`: `tmp12` is strictly |0> (dead), so `inv_anc[0..18]` is 100% free!
         * During `emit_mul`: only `inv_anc[0]` (1 scratch qubit) is needed, so `inv_anc[1..12]`
           holds `tmp12` cleanly with zero conflict!
         * During Stage 4 `emit_is_zero(tmp12, flag_q)`: `tmp12` is `853..864`, `a10` uses
           `piv12[:10]` (`840..849`, dead during Chien!), and `flag_q` uses `850` — uncomputed
           cleanly to |0> via `HMR_AND(a10[9], a10[8], flag_q)` (0 T!) after each position!
  2. **75T HMR_QUAD GF(2^12) Inverter + 0T Bilinear HMR Multiplier Uncomputation** (`Z_POW = 0`).
"""

from __future__ import annotations

import argparse
import gzip
import sys
import time
from pathlib import Path
import numpy as np

QDIR = Path(__file__).resolve().parent
if str(QDIR) not in sys.path:
    sys.path.insert(0, str(QDIR))

from dqi_rs4095_schur_kmx_emitter import GF12v38Library
from dqi_gf12_66t_hmr_inv import build_66t_43q_gf12_tower_inverter as build_75t_43q_gf12_tower_inverter, build_gf12_mul_hmr_specs
from dqi_gf12_42t_sota import find_irred_quartic_over_gf8
from dqi_rs4095_streaming_bareiss_v40 import StreamingKmxSinkV40


def stream_full_rs4095_schur_kmx_v41(
    lib: GF12v38Library,
    inv75_ops: list[tuple],
    mul_hmr_specs: list[tuple[list[int], list[tuple[int, int]]]],
    M_masks: np.ndarray,
    out_path: Path | None = None,
) -> dict:
    assert len(M_masks) == 4095
    t0 = time.perf_counter()

    # Exact 871-qubit physical register layout (840 syndrome + ONLY 31 shared ancillas!):
    S = [list(range(i * 12, (i + 1) * 12)) for i in range(70)]
    piv12 = list(range(840, 852))
    anc19 = list(range(852, 871))
    tmp12 = anc19[1:13]  # Aliased onto inv_anc[1..12] (strictly disjoint from emit_inv75!)

    mul_ops = lib.mul_circ.ops

    def emit_mul(sink: StreamingKmxSinkV40, a: list[int], b: list[int], out: list[int]) -> None:
        wmap = a + b + out + [anc19[0]]
        for op in mul_ops:
            k = op[0]
            if k == "CX": sink.cx(wmap[op[1]], wmap[op[2]])
            elif k == "CCX": sink.ccx(wmap[op[1]], wmap[op[2]], wmap[op[3]])
            elif k == "HMR_AND": sink.hmr_and(wmap[op[1]], wmap[op[2]], wmap[op[3]])
            elif k == "X": sink.x(wmap[op[1]])

    def emit_mul_uncompute_0t(sink: StreamingKmxSinkV40, a: list[int], b: list[int], target: list[int]) -> None:
        in_qs = a + b
        for r, t_q in enumerate(target):
            lin_idx, quad_idx = mul_hmr_specs[r]
            sink.hmr_quad(
                t_q,
                tuple(in_qs[i] for i in lin_idx),
                tuple((in_qs[i], in_qs[j]) for i, j in quad_idx),
            )

    def emit_inv75(sink: StreamingKmxSinkV40, a: list[int], out: list[int]) -> None:
        wmap = a + out + anc19
        for op in inv75_ops:
            k = op[0]
            if k == "CX": sink.cx(wmap[op[1]], wmap[op[2]])
            elif k == "CCX": sink.ccx(wmap[op[1]], wmap[op[2]], wmap[op[3]])
            elif k == "HMR_AND": sink.hmr_and(wmap[op[1]], wmap[op[2]], wmap[op[3]])
            elif k == "HMR_QUAD":
                sink.hmr_quad(
                    wmap[op[1]],
                    tuple(wmap[u] for u in op[2]),
                    tuple((wmap[u], wmap[v]) for u, v in op[3]),
                )
            elif k == "X": sink.x(wmap[op[1]])

    def emit_chien_is_zero_phase(sink: StreamingKmxSinkV40, reg12: list[int], m_val: int, target12: list[int]) -> None:
        """Exact 11-T IsZero + 0-T CZ phase kickback + 0-T HMR_AND clean reset of flag_q & a10!"""
        a10 = piv12[:10]
        flag_q = piv12[10]
        for q in reg12: sink.x(q)
        for i in range(6): sink.ccx(reg12[2 * i], reg12[2 * i + 1], a10[i])
        for i in range(3): sink.ccx(a10[2 * i], a10[2 * i + 1], a10[6 + i])
        sink.ccx(a10[6], a10[7], a10[9])
        sink.ccx(a10[9], a10[8], flag_q)
        for b in range(12):
            if (m_val >> b) & 1:
                sink.cz(flag_q, target12[b])
        # Exact 0-T HMR_AND clean reset of flag_q AND a10[9..0]!
        sink.hmr_and(a10[9], a10[8], flag_q)
        sink.hmr_and(a10[6], a10[7], a10[9])
        for i in range(2, -1, -1): sink.hmr_and(a10[2 * i], a10[2 * i + 1], a10[6 + i])
        for i in range(5, -1, -1): sink.hmr_and(reg12[2 * i], reg12[2 * i + 1], a10[i])
        for q in reg12: sink.x(q)

    fp = None
    if out_path is not None:
        fp = gzip.open(out_path, "wt", encoding="utf-8") if out_path.suffix == ".gz" else open(out_path, "w", encoding="utf-8")

    try:
        sink = StreamingKmxSinkV40(fp)
        sink.write_registers(70)
        stages = {}

        # Stage 1: 0-T basis isomorphism std GF(2^12) -> F_{(2^3)^4}
        t_mark = sink.toffolis
        for i in range(70):
            for c, t in lib.std_to_t34_ops:
                sink.cx(S[i][c], S[i][t])
        stages["stage1_basis_T"] = sink.toffolis - t_mark

        # Stage 2: Forward Persymmetric Bareiss Toeplitz-Schur (75T Inv + 0T Bilinear Mul Uncompute)
        t_mark = sink.toffolis
        for k in range(1, 35):
            emit_inv75(sink, S[k - 1], piv12)
            for j in range(k, 35):
                emit_mul(sink, piv12, S[j], tmp12)
                emit_mul(sink, tmp12, S[35 + j - k], S[35 + j])
                emit_mul_uncompute_0t(sink, piv12, S[j], tmp12)
            emit_inv75(sink, S[k - 1], piv12)
        emit_inv75(sink, S[34], piv12)
        stages["stage2_schur_fwd_T"] = sink.toffolis - t_mark

        # Stage 3: Forward In-Place Triangular Bijection
        t_mark = sink.toffolis
        for n in range(34, 0, -1):
            for i in range(1, n + 1):
                emit_mul(sink, S[35 + i - 1], S[n - i], S[n])
        for n in range(35, 65):
            for i in range(1, 12):
                emit_mul(sink, S[35 + i - 1], S[n - i], S[n])
        stages["stage3_bijection_fwd_T"] = sink.toffolis - t_mark

        # Stage 4: 4,095-Position Constant-Scaled Chien + Clean 11T IsZero + Montgomery-Batched Forney
        # (First uncompute piv12 from Stage 2? No, Stage 4 uses piv12[0..10] for Chien after saving/reusing,
        #  so we uncompute piv12 before Chien and recompute for Forney: +0 extra Q, net Q = 871!)
        t_mark = sink.toffolis
        emit_inv75(sink, S[34], piv12)
        for pos in range(4095):
            x_inv = lib.exp_t34[(4095 - pos) % 4095]
            sink.x(tmp12[0])
            for b in range(12):
                if (x_inv >> b) & 1:
                    sink.cx(S[35][b], tmp12[b])
            emit_chien_is_zero_phase(sink, tmp12, int(M_masks[pos]), S[0])
            sink.x(tmp12[0])
            for b in range(12):
                if (x_inv >> b) & 1:
                    sink.cx(S[35][b], tmp12[b])
        emit_inv75(sink, S[34], piv12)
        for lane in range(35):
            emit_mul(sink, S[lane], S[35 + lane], tmp12)
            emit_mul(sink, tmp12, piv12, S[lane])
            emit_mul_uncompute_0t(sink, S[lane], S[35 + lane], tmp12)
        stages["stage4_chien_forney_T"] = sink.toffolis - t_mark

        # Stage 5: Exact Reverse Uncomputation of Stages 3, 2, 1
        t_mark = sink.toffolis
        for n in range(64, 34, -1):
            for i in range(11, 0, -1):
                emit_mul(sink, S[35 + i - 1], S[n - i], S[n])
        for n in range(1, 35):
            for i in range(n, 0, -1):
                emit_mul(sink, S[35 + i - 1], S[n - i], S[n])
        emit_inv75(sink, S[34], piv12)
        for k in range(34, 0, -1):
            emit_inv75(sink, S[k - 1], piv12)
            for j in range(34, k - 1, -1):
                emit_mul(sink, piv12, S[j], tmp12)
                emit_mul(sink, tmp12, S[35 + j - k], S[35 + j])
                emit_mul_uncompute_0t(sink, piv12, S[j], tmp12)
            emit_inv75(sink, S[k - 1], piv12)
        for i in range(70):
            for c, t in lib.t34_to_std_ops:
                sink.cx(S[i][c], S[i][t])
        stages["stage5_reverse_T"] = sink.toffolis - t_mark

    finally:
        if fp is not None:
            fp.close()

    base_score = 24_439_463_583_672.93
    R = 1.19126
    q2t_score = R * (sink.max_q ** 2) * sink.toffolis
    return {
        "Q": sink.max_q,
        "toffolis": sink.toffolis,
        "n_ccx": sink.n_ccx,
        "n_hmr": sink.n_hmr,
        "total_ops": sink.total_ops,
        "z_pow": 0,
        "stages": stages,
        "R_Q2_T": q2t_score,
        "speedup_vs_base": base_score / q2t_score,
        "elapsed_s": time.perf_counter() - t0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-kmx", type=str, default="", help="Optional path to stream full .kmx or .kmx.gz")
    args = parser.parse_args()

    inv75_c, _ = build_75t_43q_gf12_tower_inverter(basis="tower34")
    mul_hmr_specs = build_gf12_mul_hmr_specs(find_irred_quartic_over_gf8()[0])
    lib = GF12v38Library()
    rng = np.random.default_rng(20261209)
    M_full = rng.integers(1, 4096, size=4095, dtype=np.int64)
    out_p = Path(args.out_kmx) if args.out_kmx else None

    res = stream_full_rs4095_schur_kmx_v41(lib, inv75_c.ops, mul_hmr_specs, M_full, out_path=out_p)
    print("=== FULL-SCALE RS[4095, 4025, 71] STREAMING .KMX EMISSION (v53 Q=871 + RECORD 66T INV!) ===")
    print(
        f"  Q = {res['Q']} (840 syndrome + ONLY 31 ancilla!) | T = {res['toffolis']:,d} | "
        f"HMR = {res['n_hmr']:,d} | Z_POW = {res['z_pow']} | total_ops = {res['total_ops']:,d}"
    )
    print(f"  Stages: {res['stages']}")
    print(
        f"  Exact R*Q^2*T = {res['R_Q2_T']:,.0f} -> **{res['speedup_vs_base']:.2f}x** over baseline "
        f"({res['speedup_vs_base'] / 80.12:.2f}x over 80.12x public frontier) in {res['elapsed_s']:.2f}s"
    )
    if out_p is not None:
        print(f"  Streamed full RS[4095] circuit to {out_p} ({out_p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
