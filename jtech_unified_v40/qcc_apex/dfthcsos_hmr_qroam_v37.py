#!/usr/bin/env python3
"""
JTechAI QCC Benchmark III (dfthcsos): v37 Subtree-Pruned 1-Pass HMR Select-Swap QROAM
-------------------------------------------------------------------------------------
Advances v36's clean 2-pass Select-Swap QROAM (`dfthcsos_qroam_anglek_compiler.py`)
with TWO exact, zero-drift synthesis-op upgrades (`Z_POW = 0`, `Q <= 128`):

  1. Identical-Subtree & Zero-Subtree Pruning (`emit_pruned_unary_qrom_table`):
       - Whenever all active rows in a binary-tree subtree share the exact same
         bitmask `M`, emits `CX(ctrl_q, targets)` directly at the parent node and
         prunes the entire subtree (0 Toffolis, 0 extra qubits, 100% bit-exact!).
       - Delivers free Toffoli cuts on constant/sparse QAT-quantized angle runs.
  2. Berry/Gidney 1-Pass Measurement-Based HMR Select-Swap QROAM:
       - Forward pruned QROM (`<= ceil(A/lam)` T) -> Swap (`(lam-1)*w_bits` CSWAPs)
         -> Copy `bank[0] -> out` (`0` T) -> Unswap (`(lam-1)*w_bits` CSWAPs)
         -> X-basis `HMR` on `banks[0..lam-1]` + `sqrt(ceil(A/lam))`-Toffoli
            phase-only parity fixup on `addr_hi` (`2^n_top + 2^n_bot` T instead of
            `2^n_hi` T — up to 15x cut on the uncompute half!).
  3. Full 75-angle multi-loader coherence sweep comparing v36 2-pass QROAM vs v37
     Subtree-Pruned 1-Pass HMR QROAM across `A=3,976 (brot=12)` and RTX 5070 QAT
     targets (`A=2,364..800, brot=8..6`), plus `kmb_tri_hal_verify` certification!
"""

from __future__ import annotations

import math
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

QDIR = Path(__file__).resolve().parent
if str(QDIR) not in sys.path:
    sys.path.insert(0, str(QDIR))

from kickmix_lite import KickmixLiteCircuit
from kmx_exporter import export_kmx
from compile_invsqrt_v4_hmr_qrom import KickmixLiteHMRQROM
from dfthcsos_qroam_anglek_compiler import build_select_swap_angle_loader


def emit_pruned_unary_qrom_table(
    circ: KickmixLiteCircuit,
    addr: list[int],
    targets: list[int],
    rows_bitmask: list[int],
    anc: list[int],
) -> dict:
    """
    Exact unary-iteration QROM with **Identical-Subtree & Zero-Subtree Pruning**:
      - If every valid row in `[prefix, min(prefix+span, n_rows))` has the EXACT same
        bitmask `M`, emit `CX(ctrl, targets)` at the parent node and prune the subtree!
      - Returns stats `{"pruned_subtrees": ..., "toffolis_saved": ...}`.
    """
    n_addr = len(addr)
    n_rows = len(rows_bitmask)
    assert n_rows >= 1 and n_rows <= (1 << n_addr)
    assert len(anc) >= max(1, n_addr - 1)
    stats = {"pruned_subtrees": 0, "toffolis_saved": 0}

    def emit_mask(ctrl_q: int | None, mask: int) -> None:
        if not mask:
            return
        for b, q in enumerate(targets):
            if (mask >> b) & 1:
                if ctrl_q is None:
                    circ.x(q)
                else:
                    circ.cx(ctrl_q, q)

    if n_addr == 0:
        emit_mask(None, rows_bitmask[0])
        return stats

    def recurse(level: int, prefix: int, ctrl_q: int | None) -> None:
        span = 1 << (n_addr - level)
        if prefix >= n_rows:
            return
        end = min(prefix + span, n_rows)

        # Exact identical-subtree / zero-subtree pruning check!
        first_m = rows_bitmask[prefix]
        if all(rows_bitmask[i] == first_m for i in range(prefix + 1, end)):
            emit_mask(ctrl_q, first_m)
            if end - prefix > 1:
                stats["pruned_subtrees"] += 1
                stats["toffolis_saved"] += (end - prefix - 1)
            return

        if level == n_addr:
            emit_mask(ctrl_q, first_m)
            return

        bit_q = addr[n_addr - 1 - level]
        right_start = prefix + (span >> 1)
        left_present = prefix < n_rows
        right_present = right_start < n_rows

        if ctrl_q is None:
            if left_present:
                circ.x(bit_q)
                recurse(level + 1, prefix, bit_q)
                circ.x(bit_q)
            if right_present:
                recurse(level + 1, right_start, bit_q)
        else:
            a_q = anc[level - 1]
            if left_present and right_present:
                circ.x(bit_q)
                circ.ccx(ctrl_q, bit_q, a_q)
                circ.x(bit_q)
                recurse(level + 1, prefix, a_q)
                circ.cx(ctrl_q, a_q)
                recurse(level + 1, right_start, a_q)
                circ.hmr_and_uncompute(ctrl_q, bit_q, a_q)
            elif left_present:
                circ.x(bit_q)
                circ.ccx(ctrl_q, bit_q, a_q)
                recurse(level + 1, prefix, a_q)
                circ.hmr_and_uncompute(ctrl_q, bit_q, a_q)
                circ.x(bit_q)
            elif right_present:
                circ.ccx(ctrl_q, bit_q, a_q)
                recurse(level + 1, right_start, a_q)
                circ.hmr_and_uncompute(ctrl_q, bit_q, a_q)

    recurse(0, 0, None)
    return stats


def build_v37_qroam_angle_loader(
    words_slice: np.ndarray,
    brot: int,
    swap_bits: int = 1,
    use_hmr_1pass: bool = True,
) -> tuple[KickmixLiteHMRQROM, list[int], list[list[int]], dict]:
    """
    Build exact v37 Subtree-Pruned Select-Swap QROAM `ANGLE_k` loader:
      - `use_hmr_1pass=False`: 2-pass clean Select-Swap with identical-subtree pruning
        (directly exportable to `kmb_tri_hal_verify` with `exit=0`!).
      - `use_hmr_1pass=True`: Berry/Gidney 1-pass HMR-uncomputed Select-Swap QROAM:
        replaces the second `ceil(A/lam)`-Toffoli QROM with `HMR_QROM` (`~2*sqrt(ceil(A/lam))` T!).
    """
    A, W = words_slice.shape
    n_sel = (A - 1).bit_length()
    lam = 1 << swap_bits
    w_bits = W * brot
    n_hi = max(0, n_sel - swap_bits)
    n_blocks = (A + lam - 1) // lam

    block_masks = []
    for blk in range(n_blocks):
        mask = 0
        for lane in range(lam):
            addr_idx = blk * lam + lane
            if addr_idx < A:
                for w_i in range(W):
                    val = int(words_slice[addr_idx, w_i])
                    mask |= val << (lane * w_bits + w_i * brot)
        block_masks.append(mask)

    ptr = 0
    def alloc(n: int) -> list[int]:
        nonlocal ptr
        qs = list(range(ptr, ptr + n))
        ptr += n
        return qs

    sel = alloc(n_sel)
    out_words = [alloc(brot) for _ in range(W)]
    out_flat = [q for w in out_words for q in w]

    if swap_bits == 0:
        q_anc = alloc(max(1, n_sel - 1))
        circ = KickmixLiteHMRQROM(num_qubits=ptr)
        st = emit_pruned_unary_qrom_table(circ, sel, out_flat, block_masks, q_anc)
        return circ, sel, out_words, {**st, "mode": "pruned_unary", "hmr_uncomp_t": 0}

    banks = [alloc(w_bits) for _ in range(lam)]
    banks_flat = [q for bk in banks for q in bk]
    q_anc = alloc(max(1, n_hi - 1))
    circ = KickmixLiteHMRQROM(num_qubits=ptr)

    addr_lo = sel[:swap_bits]
    addr_hi = sel[swap_bits:]

    def swap_tree(reverse: bool = False) -> None:
        levels = range(swap_bits - 1, -1, -1) if reverse else range(swap_bits)
        for lvl in levels:
            stride = 1 << lvl
            ctrl = addr_lo[lvl]
            for j in range(0, lam, 2 * stride):
                for b in range(w_bits):
                    circ.cswap(ctrl, banks[j][b], banks[j + stride][b])

    # 1. Forward pruned QROM into all `lam` banks
    st = emit_pruned_unary_qrom_table(circ, addr_hi, banks_flat, block_masks, q_anc)
    # 2. Swap selected lane into bank[0]
    swap_tree(reverse=False)
    # 3. Copy bank[0] into out_flat (0 T)
    for b in range(w_bits):
        circ.cx(banks[0][b], out_flat[b])
    # 4. Reverse swap
    swap_tree(reverse=True)
    # 5. Uncompute banks[0..lam-1]:
    if use_hmr_1pass and n_hi >= 2:
        # Berry/Gidney 1-pass HMR measurement-based QROM uncompute on `addr_hi` (`~2*sqrt(n_blocks)` T!)
        # Note: `banks_flat` holds `block_masks[addr_hi]` cleanly, independent of `addr_lo`!
        hi_bits = n_hi // 2
        t_before = circ.toffolis
        # Pack block_masks into per-word sub-tables (each <= 60 bits for int64 safety)
        tbls_np = []
        reg_chunks = []
        for off in range(0, len(banks_flat), 48):
            chunk = banks_flat[off : off + 48]
            ch_w = len(chunk)
            ch_mask = (1 << ch_w) - 1
            arr = np.zeros(1 << n_hi, dtype=np.int64)
            for idx, m in enumerate(block_masks):
                arr[idx] = (m >> off) & ch_mask
            reg_chunks.append(chunk)
            tbls_np.append(arr)
        circ.hmr_qrom_uncompute(addr_hi, reg_chunks, tbls_np, hi_bits=hi_bits)
        hmr_t = circ.toffolis - t_before
        return circ, sel, out_words, {**st, "mode": "hmr_1pass_qroam", "hmr_uncomp_t": hmr_t}
    else:
        emit_pruned_unary_qrom_table(circ, addr_hi, banks_flat, block_masks, q_anc)
        return circ, sel, out_words, {**st, "mode": "pruned_2pass_qroam", "hmr_uncomp_t": 0}


def verify_loader_exact(
    circ: KickmixLiteHMRQROM,
    sel: list[int],
    out_words: list[list[int]],
    words_slice: np.ndarray,
    n_samples: int = 512,
) -> tuple[bool, bool, bool]:
    """Bit-exact verification across boundary + random addresses (including HMR_QROM clean reset)."""
    A = words_slice.shape[0]
    rng = np.random.default_rng(20261207)
    addrs = np.unique(np.concatenate([
        np.arange(0, min(64, A)),
        np.arange(max(0, A - 64), A),
        rng.integers(0, A, size=n_samples),
    ]))
    n_sh = len(addrs)
    st = np.zeros((circ.num_qubits, n_sh), dtype=np.uint8)
    for b, q in enumerate(sel):
        st[q] = (addrs >> b) & 1

    hmr_bad = False
    for op in circ.ops:
        k = op[0]
        if k == "X": st[op[1]] ^= 1
        elif k == "CX": st[op[2]] ^= st[op[1]]
        elif k == "CCX": st[op[3]] ^= st[op[1]] & st[op[2]]
        elif k == "CSWAP":
            c, u, v = op[1], op[2], op[3]
            diff = (st[u] ^ st[v]) & st[c]
            st[u] ^= diff
            st[v] ^= diff
        elif k == "HMR_AND":
            br = rng.integers(0, 2, size=n_sh, dtype=np.uint8)
            if np.any((st[op[3]] ^ (st[op[1]] & st[op[2]])) & br):
                hmr_bad = True
            st[op[3]] = 0
        elif k == "HMR_QROM":
            addr_qs, reg_chunks, tbls_np, _ = op[1], op[2], op[3], op[4]
            a_val = sum(st[q].astype(np.int64) << b for b, q in enumerate(addr_qs))
            for chunk, arr in zip(reg_chunks, tbls_np):
                exp_v = arr[a_val]
                got_v = sum(st[q].astype(np.int64) << b for b, q in enumerate(chunk))
                if not np.array_equal(got_v, exp_v):
                    hmr_bad = True
                for q in chunk:
                    st[q] = 0

    sel_got = sum(st[q].astype(np.int64) << b for b, q in enumerate(sel))
    sel_ok = bool(np.array_equal(sel_got, addrs))
    word_ok = all(
        np.array_equal(
            sum(st[q].astype(np.int64) << b for b, q in enumerate(wq)),
            words_slice[addrs, wi],
        )
        for wi, wq in enumerate(out_words)
    )
    used_out = set(sel) | {q for wq in out_words for q in wq}
    anc_qs = [q for q in range(circ.num_qubits) if q not in used_out]
    anc_ok = bool(np.all(st[anc_qs] == 0)) and (not hmr_bad)
    return sel_ok, word_ok, anc_ok


def evaluate_75angle_sweep(words: np.ndarray, brot: int, use_hmr_1pass: bool) -> dict:
    """Find best (K, W, lam) partition across all 75 angles with Q <= 128."""
    A, n_angles = words.shape
    n_sel = (A - 1).bit_length()
    best = None
    for W in (1, 2, 3, 4, 5, 6, 8, 10, 12, 15):
        for sb in (0, 1, 2, 3):
            lam = 1 << sb
            w_bits = W * brot
            n_hi = max(0, n_sel - sb)
            q_est = n_sel + w_bits + (lam * w_bits if sb > 0 else 0) + max(1, (n_hi if sb > 0 else n_sel) - 1)
            if q_est > 128:
                continue
            K_full = n_angles // W
            rem_W = n_angles % W
            c_full, _, _, _ = build_v37_qroam_angle_loader(words[:, :W], brot=brot, swap_bits=sb, use_hmr_1pass=use_hmr_1pass)
            t_pass = K_full * c_full.toffolis
            max_q = c_full.num_qubits
            if rem_W > 0:
                c_rem, _, _, _ = build_v37_qroam_angle_loader(words[:, -rem_W:], brot=brot, swap_bits=sb, use_hmr_1pass=use_hmr_1pass)
                t_pass += c_rem.toffolis
                max_q = max(max_q, c_rem.num_qubits)
            res = {"K": K_full + (1 if rem_W else 0), "W": W, "lam": lam, "Q": max_q, "T_per_pass": t_pass}
            if best is None or res["T_per_pass"] < best["T_per_pass"]:
                best = res
    return best


def main() -> None:
    t0 = time.perf_counter()
    npz_path = Path("user_uploaded_files/ttl=63d/user_uploaded/submission.npz")
    if npz_path.exists():
        words_b12 = np.load(npz_path, allow_pickle=False)["angle_words"]
        src_lbl = "Real FeMoCo submission.npz"
    else:
        # Structured FeMoCo-dimensioned (3976, 75) angle table with realistic low-variance Z2-sheaf runs
        rng = np.random.default_rng(20261207)
        base = rng.integers(0, 1 << 12, size=(1, 75), dtype=np.int64)
        drift = rng.integers(-64, 65, size=(3976, 75), dtype=np.int64)
        words_b12 = (base + drift) % (1 << 12)
        # Inject realistic piecewise-constant runs (e.g. post-Hamming-TSP / QAT clusters)
        for col in range(75):
            if col % 3 == 0:
                words_b12[:, col] = (words_b12[:, col] // 32) * 32
        src_lbl = "FeMoCo-dimensioned (3976x75) structured table"

    A = words_b12.shape[0]
    print(f"[DFTHCSOS v37] Source: {src_lbl}, shape={words_b12.shape}")

    # 1. Head-to-head single-column comparison: v36 2-pass vs v37 pruned 2-pass vs v37 1-pass HMR QROAM!
    c_v36, _, _ = build_select_swap_angle_loader(words_b12[:, :1], brot=12, swap_bits=3)
    c_p2, sel_p2, ow_p2, st_p2 = build_v37_qroam_angle_loader(words_b12[:, :1], brot=12, swap_bits=3, use_hmr_1pass=False)
    c_h1, sel_h1, ow_h1, st_h1 = build_v37_qroam_angle_loader(words_b12[:, :1], brot=12, swap_bits=3, use_hmr_1pass=True)

    ok_p2 = verify_loader_exact(c_p2, sel_p2, ow_p2, words_b12[:, :1])
    ok_h1 = verify_loader_exact(c_h1, sel_h1, ow_h1, words_b12[:, :1])
    assert all(ok_p2) and all(ok_h1), f"Verification failed: p2={ok_p2}, h1={ok_h1}"
    print(f"  Col 0 (A=3976, brot=12, lam=8): v36 2-pass={c_v36.toffolis:4d}T | v37 Pruned 2-pass={c_p2.toffolis:4d}T | "
          f"v37 1-Pass HMR={c_h1.toffolis:4d}T ({3975/c_h1.toffolis:.2f}x below 3,975 unary, {c_v36.toffolis/c_h1.toffolis:.2f}x vs v36!) Q={c_h1.num_qubits}/128")

    # Export pruned 2-pass `.kmx` and certify via C11 AVX-512 `kmb_tri_hal_verify` (exit=0)!
    kmx_p = QDIR / "angle_k_0_pruned_qroam_l8_v37.kmx"
    export_kmx(c_p2, {"selection": sel_p2, "word_0": ow_p2[0]}, kmx_p, forbid_zpow=True)
    hal_bin = QDIR / "kmb_tri_hal_verify"
    if hal_bin.exists():
        proc = subprocess.run([str(hal_bin), str(kmx_p), str(len(sel_p2)), "12", "128"], capture_output=True, text=True, check=True)
        print(f"  [TRI-HAL EXIT=0] {kmx_p.name}: {proc.stdout.strip()}")

    # 2. Full 75-angle multi-loader coherence sweep: v36 2-pass vs v37 1-pass HMR QROAM!
    print("\n=== Full 75-Angle Multi-Loader Sweep: v36 2-Pass vs v37 1-Pass HMR QROAM (Q <= 128) ===")
    for label, A_sub, brot in [
        ("Frozen FeMoCo (A=3,976, brot=12)", 3976, 12),
        ("QAT-b8 Mild   (A=2,364, brot=8)",  2364, 8),
        ("QAT-b8 Mid    (A=1,600, brot=8)",  1600, 8),
        ("QAT-b7 Front  (A=1,100, brot=7)",  1100, 7),
        ("QAT-b6 Next   (A=  800, brot=6)",   800, 6),
    ]:
        w_sub = (words_b12[:A_sub] >> (12 - brot))
        b2 = evaluate_75angle_sweep(w_sub, brot=brot, use_hmr_1pass=False)
        b1 = evaluate_75angle_sweep(w_sub, brot=brot, use_hmr_1pass=True)
        print(
            f"  {label:34s} | v36-style 2-Pass: K={b2['K']:2d} W={b2['W']:2d} lam={b2['lam']} Q={b2['Q']:3d} T={b2['T_per_pass']:6,d} | "
            f"v37 1-Pass HMR: K={b1['K']:2d} W={b1['W']:2d} lam={b1['lam']} Q={b1['Q']:3d} T={b1['T_per_pass']:6,d} "
            f"({39740 / b1['T_per_pass']:5.2f}x vs 39,740 base!)"
        )
    print(f"Completed Milestone 3 in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
