"""
JTechAI Pluggable `Mode / Source / Method` Bitcoin & External-Compute Testing Framework
---------------------------------------------------------------------------------------
Cleanly separates:
  - Source : Where work comes from (`StratumV1TCPClientSource`, `GenesisRegressionSource`, `ExternalJSONQueueSource`)
  - Mode   : How execution/V&V runs (`LAYER_VERIFY`, `BENCHMARK`, `LIVE_STRATUM_MINE`, `DISTRIBUTED_DISPATCH`)
  - Method : What silicon backend resolves each work slice (`C11AVX512MidstateMethod`, `PythonHashlibRefMethod`,
             `HeterogeneousZenbookMethod` concurrent CPU+Adreno OpenCL, CUDA `sm_120`, & ARM64 NEON/SHA2)
"""
from __future__ import annotations

import ctypes
import hmac
import json
import os
import queue
import socket
import struct
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from stratum_v1_emulator import build_bitcoin_header80, sha256d

_DLL_DIR_HANDLES: list[object] = []


def resolve_worker_lib(build_dir: Path, stem: str) -> Path:
    """Resolve compiled shared library across Windows (.dll) and POSIX (.so)."""
    candidates = (
        [f"{stem}.dll", f"lib{stem}.dll", f"lib{stem}.so", f"{stem}.so"]
        if sys.platform == "win32"
        else [f"lib{stem}.so", f"{stem}.so", f"{stem}.dll"]
    )
    for name in candidates:
        p = build_dir / name
        if p.exists():
            return p
    return build_dir / candidates[0]


def _register_win_dll_dirs(lib_path: Path) -> None:
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return
    for d in (lib_path.resolve().parent, Path(r"C:\Program Files\LLVM\bin")):
        if d.is_dir():
            try:
                _DLL_DIR_HANDLES.append(os.add_dll_directory(str(d)))
            except OSError:
                pass


@dataclass
class WorkSlice:
    job_id: str
    header80: bytes
    version_hex: str
    extranonce2_hex: str
    ntime_hex: str
    nonce_start: int
    nonce_count: int
    min_zero_bits: int


@dataclass
class ShareResult:
    nonces: list[int]
    hashes_checked: int
    elapsed_ms: float
    method_name: str

    @property
    def mh_per_s(self) -> float:
        return (self.hashes_checked / (self.elapsed_ms * 1e-3)) / 1e6 if self.elapsed_ms > 0 else 0.0


class PythonHashlibRefMethod:
    """Pure-Python FIPS 180-4 reference Method for differential V&V checks."""

    name = "python_hashlib_fips180_4"

    def hash_single(self, header80: bytes) -> bytes:
        return sha256d(header80)

    def solve(self, ws: WorkSlice, max_out: int = 64) -> ShareResult:
        t0 = time.perf_counter()
        prefix = ws.header80[:76]
        found: list[int] = []
        for i in range(ws.nonce_count):
            n = (ws.nonce_start + i) & 0xFFFFFFFF
            h_disp = sha256d(prefix + struct.pack("<I", n))[::-1]
            h_int = int.from_bytes(h_disp, "big")
            lz = 256 - h_int.bit_length() if h_int else 256
            if lz >= ws.min_zero_bits:
                found.append(n)
                if len(found) >= max_out:
                    break
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        return ShareResult(
            nonces=found,
            hashes_checked=ws.nonce_count,
            elapsed_ms=elapsed_ms,
            method_name=self.name,
        )


class C11AVX512MidstateMethod:
    """Native compiled C ABI worker (AVX-512, ARM64 SHA2/NEON, Adreno OpenCL, or CUDA sm_120)."""

    name = "c11_avx512_midstate_omp"

    def __init__(self, so_path: Path, n_threads: int = 2, backend_name: str | None = None):
        p = Path(so_path)
        _register_win_dll_dirs(p)
        self.lib = ctypes.CDLL(str(p))
        self.n_threads = n_threads
        if backend_name:
            self.name = backend_name
        self.lib.btc_sha256d_header.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        self.lib.btc_sha256d_header.restype = None
        self.lib.btc_scan_midstate_range.argtypes = [
            ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int,
            ctypes.c_int, ctypes.POINTER(ctypes.c_uint32), ctypes.c_int, ctypes.POINTER(ctypes.c_double),
        ]
        self.lib.btc_scan_midstate_range.restype = ctypes.c_int

    def hash_single(self, header80: bytes) -> bytes:
        out = ctypes.create_string_buffer(32)
        self.lib.btc_sha256d_header(header80, out)
        return out.raw

    def solve(self, ws: WorkSlice, max_out: int = 64) -> ShareResult:
        buf = (ctypes.c_uint32 * max_out)()
        elapsed = ctypes.c_double(0.0)
        n = self.lib.btc_scan_midstate_range(
            ws.header80, ws.nonce_start, ws.nonce_count, ws.min_zero_bits,
            self.n_threads, buf, max_out, ctypes.byref(elapsed),
        )
        return ShareResult(
            nonces=[int(buf[i]) for i in range(n)],
            hashes_checked=ws.nonce_count,
            elapsed_ms=float(elapsed.value),
            method_name=self.name,
        )


class HeterogeneousZenbookMethod:
    """Concurrent Oryon CPU + Adreno OpenCL 3.0 zero-copy work-slice splitter."""

    name = "zenbook_hybrid_cpu_opencl"

    def __init__(
        self,
        cpu_method: C11AVX512MidstateMethod,
        gpu_method: C11AVX512MidstateMethod,
        gpu_fraction: float | None = None,
        min_split_count: int = 1 << 19,
    ):
        self.cpu_method = cpu_method
        self.gpu_method = gpu_method
        self.min_split_count = min_split_count
        if gpu_fraction is None:
            probe_hdr = b"\x00" * 80
            ws_warm = WorkSlice("warm", probe_hdr, "00000001", "00000000", "00000000", 0, 1 << 18, 24)
            cpu_method.solve(ws_warm, max_out=4)
            gpu_method.solve(ws_warm, max_out=4)
            ws_probe = WorkSlice("calib", probe_hdr, "00000001", "00000000", "00000000", 0, 1 << 21, 24)
            rc = cpu_method.solve(ws_probe, max_out=8)
            rg = gpu_method.solve(ws_probe, max_out=8)
            cm = max(rc.mh_per_s, 1e-3)
            gm = max(rg.mh_per_s, 1e-3)
            self.gpu_fraction = min(0.90, max(0.10, gm / (cm + gm)))
            self.faster_single = gpu_method if gm >= cm else cpu_method
        else:
            self.gpu_fraction = gpu_fraction
            self.faster_single = gpu_method if gpu_fraction >= 0.5 else cpu_method

    def hash_single(self, header80: bytes) -> bytes:
        return self.cpu_method.hash_single(header80)

    def solve(self, ws: WorkSlice, max_out: int = 64) -> ShareResult:
        if ws.nonce_count < self.min_split_count:
            res = self.faster_single.solve(ws, max_out=max_out)
            res.method_name = self.name
            return res

        gpu_cnt = int(ws.nonce_count * self.gpu_fraction)
        cpu_cnt = ws.nonce_count - gpu_cnt
        ws_gpu = WorkSlice(
            ws.job_id, ws.header80, ws.version_hex, ws.extranonce2_hex, ws.ntime_hex,
            ws.nonce_start, gpu_cnt, ws.min_zero_bits,
        )
        ws_cpu = WorkSlice(
            ws.job_id, ws.header80, ws.version_hex, ws.extranonce2_hex, ws.ntime_hex,
            (ws.nonce_start + gpu_cnt) & 0xFFFFFFFF, cpu_cnt, ws.min_zero_bits,
        )
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_gpu = pool.submit(self.gpu_method.solve, ws_gpu, max_out)
            f_cpu = pool.submit(self.cpu_method.solve, ws_cpu, max_out)
            rg = f_gpu.result()
            rc = f_cpu.result()
        wall_ms = (time.perf_counter() - t0) * 1e3
        merged = sorted(set(rg.nonces) | set(rc.nonces))[:max_out]
        return ShareResult(
            nonces=merged,
            hashes_checked=ws.nonce_count,
            elapsed_ms=wall_ms,
            method_name=self.name,
        )


class StratumV1TCPClientSource:
    """Live TCP/JSON-RPC Stratum V1 client (works against local emulator OR external pools!)."""

    def __init__(self, host: str, port: int, worker_name: str = "jtechai.devn1"):
        self.host = host
        self.port = port
        self.worker_name = worker_name
        self.sock: socket.socket | None = None
        self.buf = b""
        self.req_id = 1
        self.extranonce1 = ""
        self.extranonce2_size = 4
        self.version_mask = 0
        self.current_job: dict | None = None
        self.difficulty = 1.0

    def _send_req(self, method: str, params: list) -> int:
        assert self.sock is not None
        rid = self.req_id
        self.req_id += 1
        self.sock.sendall((json.dumps({"id": rid, "method": method, "params": params}) + "\n").encode("utf-8"))
        return rid

    def _recv_msg(self) -> dict:
        assert self.sock is not None
        while b"\n" not in self.buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise ConnectionError("Stratum server closed connection")
            self.buf += chunk
        line, self.buf = self.buf.split(b"\n", 1)
        return json.loads(line.decode("utf-8"))

    def connect_and_handshake(self) -> dict:
        self.sock = socket.create_connection((self.host, self.port), timeout=5.0)
        # 1. BIP-320 mining.configure
        self._send_req("mining.configure", [["version-rolling"], {"version-rolling.mask": "1fffe000", "version-rolling.min-bit-count": 2}])
        cfg = self._recv_msg()
        self.version_mask = int(cfg["result"].get("version-rolling.mask", "0"), 16)
        # 2. mining.subscribe
        self._send_req("mining.subscribe", ["jtech-ftqc-v35/1.0"])
        sub = self._recv_msg()
        self.extranonce1 = sub["result"][1]
        self.extranonce2_size = int(sub["result"][2])
        # 3. mining.authorize
        self._send_req("mining.authorize", [self.worker_name, "x"])
        auth_ok = False
        while self.current_job is None or not auth_ok:
            msg = self._recv_msg()
            if msg.get("method") == "mining.set_difficulty":
                self.difficulty = float(msg["params"][0])
            elif msg.get("method") == "mining.notify":
                p = msg["params"]
                self.current_job = {
                    "job_id": p[0], "prevhash": p[1], "coinb1": p[2], "coinb2": p[3],
                    "merkle_branch": p[4], "version": p[5], "nbits": p[6], "ntime": p[7],
                }
            elif msg.get("result") is True:
                auth_ok = True
        return {
            "extranonce1": self.extranonce1,
            "version_mask": f"{self.version_mask:08x}",
            "job_id": self.current_job["job_id"],
            "difficulty": self.difficulty,
        }

    def next_work_slice(self, extranonce2_int: int, version_roll_idx: int, nonce_start: int, nonce_count: int, min_zero_bits: int) -> WorkSlice:
        assert self.current_job is not None
        j = self.current_job
        en2_hex = extranonce2_int.to_bytes(self.extranonce2_size, "big").hex()
        v_base = int(j["version"], 16)
        v_rolled = (v_base & ~self.version_mask) | (((version_roll_idx << 13) & self.version_mask))
        ver_hex = f"{v_rolled:08x}"
        hdr80 = build_bitcoin_header80(
            ver_hex, j["prevhash"], j["coinb1"], self.extranonce1, en2_hex, j["coinb2"],
            j["merkle_branch"], j["ntime"], j["nbits"], "00000000",
        )
        return WorkSlice(
            job_id=j["job_id"], header80=hdr80, version_hex=ver_hex,
            extranonce2_hex=en2_hex, ntime_hex=j["ntime"],
            nonce_start=nonce_start, nonce_count=nonce_count, min_zero_bits=min_zero_bits,
        )

    def submit_share(self, ws: WorkSlice, nonce_int: int) -> dict:
        nonce_hex = struct.pack("<I", nonce_int)[::-1].hex()
        self._send_req("mining.submit", [
            self.worker_name, ws.job_id, ws.extranonce2_hex, ws.ntime_hex, nonce_hex, ws.version_hex,
        ])
        return self._recv_msg()

    def close(self) -> None:
        if self.sock:
            self.sock.close()


class DistributedSliceDispatcher:
    """
    Phase 4 DISTRIBUTED_WORKER_MODE TCP/JSON work-slice dispatcher + HMAC Ledger recorder.
    Routes pending WorkSlice ranges to connected workers without coupling protocol/Stratum
    framing to any specific silicon Method.
    """

    def __init__(
        self,
        stratum_client: StratumV1TCPClientSource | None = None,
        ledger=None,
        host: str = "127.0.0.1",
        port: int = 0,
    ) -> None:
        self.host = host
        self.port = port
        self.stratum_client = stratum_client
        if ledger is None:
            from sheaf_verify import Ledger
            ledger = Ledger()
        self.ledger = ledger
        self._slices: dict[tuple[str, str, str], WorkSlice] = {}
        self._queue: queue.Queue[WorkSlice] = queue.Queue()
        self._lock = threading.Lock()
        self._stop_ev = threading.Event()
        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._handlers: list[threading.Thread] = []
        self.accepted_shares = 0
        self.rejected_shares = 0
        self.total_hashes = 0

    def enqueue_slice(self, ws: WorkSlice) -> None:
        key = (ws.job_id, ws.extranonce2_hex, ws.version_hex)
        self._slices[key] = ws
        self._queue.put(ws)
        with self._lock:
            self.ledger.append_event("slice_enqueued", {
                "job_id": ws.job_id,
                "extranonce2": ws.extranonce2_hex,
                "version": ws.version_hex,
                "nonce_start": ws.nonce_start,
                "nonce_count": ws.nonce_count,
                "min_zero_bits": ws.min_zero_bits,
            })

    def start(self) -> int:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self.host, self.port))
        srv.listen(32)
        srv.settimeout(0.2)
        self._sock = srv
        self.port = srv.getsockname()[1]
        self._thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._thread.start()
        return self.port

    def _accept_loop(self) -> None:
        assert self._sock is not None
        while not self._stop_ev.is_set():
            try:
                conn, addr = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            t = threading.Thread(target=self._handle_conn, args=(conn, addr), daemon=True)
            t.start()
            self._handlers.append(t)

    def _handle_conn(self, conn: socket.socket, addr) -> None:
        with conn:
            f_in = conn.makefile("r", encoding="utf-8")
            for line in f_in:
                line = line.strip()
                if not line:
                    continue
                req = json.loads(line)
                op = req.get("op")
                if op == "pull_slice":
                    try:
                        ws = self._queue.get_nowait()
                    except queue.Empty:
                        resp = {"op": "done"}
                    else:
                        with self._lock:
                            self.ledger.append_event("slice_dispatched", {
                                "worker_id": req.get("worker_id", "unknown"),
                                "peer": f"{addr[0]}:{addr[1]}",
                                "job_id": ws.job_id,
                                "extranonce2": ws.extranonce2_hex,
                                "nonce_start": ws.nonce_start,
                                "nonce_count": ws.nonce_count,
                            })
                        resp = {
                            "op": "work_slice",
                            "slice": {
                                "job_id": ws.job_id,
                                "header80_hex": ws.header80.hex(),
                                "version_hex": ws.version_hex,
                                "extranonce2_hex": ws.extranonce2_hex,
                                "ntime_hex": ws.ntime_hex,
                                "nonce_start": ws.nonce_start,
                                "nonce_count": ws.nonce_count,
                                "min_zero_bits": ws.min_zero_bits,
                            },
                        }
                elif op == "submit_result":
                    key = (req["job_id"], req["extranonce2_hex"], req["version_hex"])
                    ws = self._slices.get(key)
                    acc = 0
                    rej = 0
                    nonces = [int(n) for n in req.get("nonces", [])]
                    hashes = int(req.get("hashes_checked", 0))
                    with self._lock:
                        self.total_hashes += hashes
                        for n in nonces:
                            ok = False
                            if self.stratum_client is not None and ws is not None:
                                r_msg = self.stratum_client.submit_share(ws, n)
                                ok = (r_msg.get("result") is True)
                            if ok:
                                acc += 1
                                self.accepted_shares += 1
                            else:
                                rej += 1
                                self.rejected_shares += 1
                            self.ledger.append_event("share_receipt", {
                                "worker_id": req.get("worker_id", "unknown"),
                                "method": req.get("method_name", ""),
                                "job_id": req["job_id"],
                                "nonce": n,
                                "accepted": ok,
                            })
                        self.ledger.append_event("slice_completed", {
                            "worker_id": req.get("worker_id", "unknown"),
                            "method": req.get("method_name", ""),
                            "hashes_checked": hashes,
                            "elapsed_ms": float(req.get("elapsed_ms", 0.0)),
                            "shares_found": len(nonces),
                        })
                    resp = {"op": "ack", "accepted": acc, "rejected": rej}
                else:
                    resp = {"op": "error", "detail": f"unknown op {op}"}
                conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))

    def stop(self) -> None:
        self._stop_ev.set()
        if self._sock:
            try:
                self._sock.close()
            except OSError:
                pass
        if self._thread:
            self._thread.join(timeout=2.0)


class DistributedWorkerClient:
    """Worker client connecting to DistributedSliceDispatcher over TCP/JSON."""

    def __init__(self, host: str, port: int, method, worker_id: str) -> None:
        self.host = host
        self.port = port
        self.method = method
        self.worker_id = worker_id

    def run_until_empty(self) -> dict:
        slices_done = 0
        total_hashes = 0
        shares_submitted = 0
        accepted = 0
        rejected = 0
        with socket.create_connection((self.host, self.port), timeout=5.0) as sock:
            f_in = sock.makefile("r", encoding="utf-8")
            while True:
                sock.sendall((json.dumps({
                    "op": "pull_slice",
                    "worker_id": self.worker_id,
                    "backend": getattr(self.method, "name", "unknown"),
                }) + "\n").encode("utf-8"))
                msg = json.loads(f_in.readline())
                if msg.get("op") == "done":
                    break
                sl = msg["slice"]
                ws = WorkSlice(
                    job_id=sl["job_id"],
                    header80=bytes.fromhex(sl["header80_hex"]),
                    version_hex=sl["version_hex"],
                    extranonce2_hex=sl["extranonce2_hex"],
                    ntime_hex=sl["ntime_hex"],
                    nonce_start=int(sl["nonce_start"]),
                    nonce_count=int(sl["nonce_count"]),
                    min_zero_bits=int(sl["min_zero_bits"]),
                )
                res = self.method.solve(ws, max_out=64)
                sock.sendall((json.dumps({
                    "op": "submit_result",
                    "worker_id": self.worker_id,
                    "job_id": ws.job_id,
                    "extranonce2_hex": ws.extranonce2_hex,
                    "ntime_hex": ws.ntime_hex,
                    "version_hex": ws.version_hex,
                    "nonces": res.nonces,
                    "hashes_checked": res.hashes_checked,
                    "elapsed_ms": res.elapsed_ms,
                    "method_name": res.method_name,
                }) + "\n").encode("utf-8"))
                ack = json.loads(f_in.readline())
                slices_done += 1
                total_hashes += res.hashes_checked
                shares_submitted += len(res.nonces)
                accepted += int(ack.get("accepted", 0))
                rejected += int(ack.get("rejected", 0))
        return {
            "worker_id": self.worker_id,
            "method": getattr(self.method, "name", "unknown"),
            "slices_done": slices_done,
            "total_hashes": total_hashes,
            "shares_submitted": shares_submitted,
            "accepted": accepted,
            "rejected": rejected,
        }
