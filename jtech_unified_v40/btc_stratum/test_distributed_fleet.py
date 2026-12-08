#!/usr/bin/env python3
"""
End-to-end test for Phase 4 DISTRIBUTED_WORKER_MODE + HMAC sheaf_verify.Ledger:
  1. Launches StratumV1PoolEmulator + StratumV1TCPClientSource on localhost.
  2. Starts DistributedSliceDispatcher backed by an HMAC-SHA256 Ledger.
  3. Enqueues BIP-320 rolled WorkSlices and executes concurrent DistributedWorkerClients
     (`zenbook.oryon_cpu` via btc_worker_v36 + `zenbook.adreno_opencl` via btc_worker_opencl).
  4. Asserts accepted >= 8, rejected == 0, verifies the intact HMAC chain, and confirms
     tamper detection on a mutated event fails `verify_chain()`.
"""
from __future__ import annotations

import copy
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from framework import (  # noqa: E402
    C11AVX512MidstateMethod,
    DistributedSliceDispatcher,
    DistributedWorkerClient,
    StratumV1TCPClientSource,
    resolve_worker_lib,
)
from sheaf_verify import Ledger  # noqa: E402
from stratum_v1_emulator import StratumV1PoolEmulator  # noqa: E402


def main() -> int:
    build_dir = ROOT / "build"
    cpu_lib = resolve_worker_lib(build_dir, "btc_worker_v36")
    ocl_lib = resolve_worker_lib(build_dir, "btc_worker_opencl")

    pool = StratumV1PoolEmulator(host="127.0.0.1", port=0, share_zero_bits=18)
    pool_port = pool.start()
    stratum_cli = StratumV1TCPClientSource("127.0.0.1", pool_port, worker_name="zenbook.fleet_coordinator")
    stratum_cli.connect_and_handshake()

    ledger = Ledger(secret_key=b"zenbook-arm64-fleet-hmac-v44")
    dispatcher = DistributedSliceDispatcher(stratum_client=stratum_cli, ledger=ledger, host="127.0.0.1", port=0)
    disp_port = dispatcher.start()

    try:
        # Enqueue 8 independent WorkSlices (1M nonces each) across 2 workers -> ~32 expected shares
        for idx in range(8):
            ws = stratum_cli.next_work_slice(
                extranonce2_int=idx + 1,
                version_roll_idx=idx,
                nonce_start=0,
                nonce_count=1 << 20,
                min_zero_bits=18,
            )
            dispatcher.enqueue_slice(ws)

        cpu_worker = DistributedWorkerClient(
            "127.0.0.1",
            disp_port,
            C11AVX512MidstateMethod(cpu_lib, n_threads=8, backend_name="oryon_cpu_sha2"),
            worker_id="zenbook.oryon_cpu",
        )
        gpu_worker = DistributedWorkerClient(
            "127.0.0.1",
            disp_port,
            C11AVX512MidstateMethod(ocl_lib, n_threads=1, backend_name="adreno_opencl_3_0"),
            worker_id="zenbook.adreno_opencl",
        )

        with ThreadPoolExecutor(max_workers=2) as ex:
            f_cpu = ex.submit(cpu_worker.run_until_empty)
            f_gpu = ex.submit(gpu_worker.run_until_empty)
            res_cpu = f_cpu.result()
            res_gpu = f_gpu.result()

        assert dispatcher.accepted_shares >= 8, f"Expected >= 8 accepted shares, got {dispatcher.accepted_shares}"
        assert dispatcher.rejected_shares == 0, f"Unexpected rejections: {dispatcher.rejected_shares}"
        assert len(pool.accepted_shares) == dispatcher.accepted_shares
        assert len(pool.rejected_shares) == 0

        ok, count, err = ledger.verify_chain()
        assert ok and count == len(ledger.events) and err is None, f"Ledger verify failed: {ok} {count} {err}"

        # Negative test: mutate one event in a copy and assert tamper detection catches it
        tampered = Ledger(secret_key=b"zenbook-arm64-fleet-hmac-v44")
        tampered.events = copy.deepcopy(ledger.events)
        tampered.events[0]["payload"]["nonce_count"] = 999
        t_ok, t_idx, t_reason = tampered.verify_chain()
        assert (not t_ok) and t_idx == 0 and t_reason is not None, "Tamper detection failed!"

        print(
            f"[PASS] Distributed Fleet (v44): accepted={dispatcher.accepted_shares} rejected={dispatcher.rejected_shares} | "
            f"cpu_slices={res_cpu['slices_done']} acc={res_cpu['accepted']} | "
            f"gpu_slices={res_gpu['slices_done']} acc={res_gpu['accepted']}"
        )
        print(f"[PASS] HMAC Ledger: verified={count} events | tamper_test=DETECTED ({t_reason})")
    finally:
        dispatcher.stop()
        stratum_cli.close()
        pool.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
