"""
Real-Protocol Local Bitcoin Stratum V1 TCP/JSON-RPC Pool Emulator (with BIP-320 Version-Rolling).
Implements: mining.configure, mining.subscribe, mining.authorize, mining.set_difficulty,
            mining.notify, and mining.submit with exact double-SHA256 share verification!
"""
from __future__ import annotations

import hashlib
import json
import socket
import struct
import threading
import time
from dataclasses import dataclass, field


def sha256d(data: bytes) -> bytes:
    return hashlib.sha256(hashlib.sha256(data).digest()).digest()


def swap_stratum_prevhash(prevhash_hex: str) -> bytes:
    """Stratum V1 encodes prevhash as 8 big-endian 32-bit words; wire header uses little-endian words."""
    raw = bytes.fromhex(prevhash_hex)
    return b"".join(raw[i:i+4][::-1] for i in range(0, 32, 4))


def build_bitcoin_header80(
    version_hex: str,
    prevhash_hex: str,
    coinb1_hex: str,
    extranonce1_hex: str,
    extranonce2_hex: str,
    coinb2_hex: str,
    merkle_branch: list[str],
    ntime_hex: str,
    nbits_hex: str,
    nonce_hex: str,
) -> bytes:
    coinbase = bytes.fromhex(coinb1_hex + extranonce1_hex + extranonce2_hex + coinb2_hex)
    merkle = sha256d(coinbase)
    for branch_hex in merkle_branch:
        merkle = sha256d(merkle + bytes.fromhex(branch_hex))
    version_le = bytes.fromhex(version_hex)[::-1]
    prevhash_le = swap_stratum_prevhash(prevhash_hex)
    ntime_le = bytes.fromhex(ntime_hex)[::-1]
    nbits_le = bytes.fromhex(nbits_hex)[::-1]
    nonce_le = bytes.fromhex(nonce_hex)[::-1]
    return version_le + prevhash_le + merkle + ntime_le + nbits_le + nonce_le


@dataclass
class StratumJob:
    job_id: str
    prevhash: str
    coinb1: str
    coinb2: str
    merkle_branch: list[str]
    version: str
    nbits: str
    ntime: str
    clean_jobs: bool = True


class StratumV1PoolEmulator:
    """Live local TCP Stratum V1 server for end-to-end mining API testing & V&V."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0, share_zero_bits: int = 18):
        self.host = host
        self.port = port
        self.share_zero_bits = share_zero_bits
        self.version_mask = 0x1FFFE000  # Official BIP-320 version-rolling mask
        self.extranonce1 = "deadbeef"
        self.extranonce2_size = 4
        self.jobs: dict[str, StratumJob] = {}
        self.accepted_shares: list[dict] = []
        self.rejected_shares: list[dict] = []
        self._seen: set[tuple] = set()
        self._stop = threading.Event()
        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None

        # Create initial live synthetic Stratum V1 job
        j1 = StratumJob(
            job_id="jtech_job_0001",
            prevhash="000000000000000000024bead8df69990852c202db0e0097c1a12ea637d7e96d",
            coinb1="01000000010000000000000000000000000000000000000000000000000000000000000000ffffffff20020862062f503253482f04b8864e5008",
            coinb2="072f736c7573682f000000000100f2052a010000001976a914d23fcdf86f7e756a64a7a9688ef9903327048ed988ac00000000",
            merkle_branch=[],
            version="20000000",
            nbits="17034219",
            ntime="6755a1c0",
            clean_jobs=True,
        )
        self.jobs[j1.job_id] = j1

    def start(self) -> int:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((self.host, self.port))
        self.port = self._sock.getsockname()[1]
        self._sock.listen(8)
        self._sock.settimeout(0.2)
        self._thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._thread.start()
        return self.port

    def stop(self) -> None:
        self._stop.set()
        if self._sock:
            try:
                self._sock.close()
            except OSError:
                pass
        if self._thread:
            self._thread.join(timeout=2.0)

    def _accept_loop(self) -> None:
        assert self._sock is not None
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle_client, args=(conn,), daemon=True).start()

    def _send(self, conn: socket.socket, obj: dict) -> None:
        conn.sendall((json.dumps(obj) + "\n").encode("utf-8"))

    def _handle_client(self, conn: socket.socket) -> None:
        buf = b""
        with conn:
            conn.settimeout(1.0)
            while not self._stop.is_set():
                try:
                    chunk = conn.recv(4096)
                except socket.timeout:
                    continue
                except OSError:
                    break
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    if not line.strip():
                        continue
                    req = json.loads(line.decode("utf-8"))
                    self._dispatch(conn, req)

    def _dispatch(self, conn: socket.socket, req: dict) -> None:
        rid = req.get("id")
        method = req.get("method")
        params = req.get("params", [])

        if method == "mining.configure":
            self._send(conn, {
                "id": rid,
                "result": {
                    "version-rolling": True,
                    "version-rolling.mask": f"{self.version_mask:08x}",
                },
                "error": None,
            })
        elif method == "mining.subscribe":
            self._send(conn, {
                "id": rid,
                "result": [
                    [["mining.set_difficulty", "sub_diff_1"], ["mining.notify", "sub_not_1"]],
                    self.extranonce1,
                    self.extranonce2_size,
                ],
                "error": None,
            })
        elif method == "mining.authorize":
            self._send(conn, {"id": rid, "result": True, "error": None})
            # Push difficulty and initial job immediately per Stratum V1 spec
            diff_val = float(2 ** (self.share_zero_bits - 32))
            self._send(conn, {"id": None, "method": "mining.set_difficulty", "params": [diff_val]})
            j = self.jobs["jtech_job_0001"]
            self._send(conn, {
                "id": None,
                "method": "mining.notify",
                "params": [j.job_id, j.prevhash, j.coinb1, j.coinb2, j.merkle_branch, j.version, j.nbits, j.ntime, j.clean_jobs],
            })
        elif method == "mining.submit":
            worker, job_id, en2, ntime, nonce_hex = params[:5]
            ver_bits = params[5] if len(params) > 5 else None
            job = self.jobs.get(job_id)
            if not job:
                self.rejected_shares.append({"reason": "job_not_found", "job_id": job_id})
                self._send(conn, {"id": rid, "result": False, "error": [21, "Job not found", None]})
                return
            key = (job_id, en2, ntime, nonce_hex, ver_bits)
            if key in self._seen:
                self.rejected_shares.append({"reason": "duplicate", "key": key})
                self._send(conn, {"id": rid, "result": False, "error": [22, "Duplicate share", None]})
                return
            self._seen.add(key)

            # Apply BIP-320 version-rolling if provided
            v_int = int(job.version, 16)
            if ver_bits:
                vb = int(ver_bits, 16)
                v_int = (v_int & ~self.version_mask) | (vb & self.version_mask)
            ver_hex = f"{v_int:08x}"

            hdr80 = build_bitcoin_header80(
                ver_hex, job.prevhash, job.coinb1, self.extranonce1, en2, job.coinb2,
                job.merkle_branch, ntime, job.nbits, nonce_hex,
            )
            h_disp = sha256d(hdr80)[::-1]
            h_int = int.from_bytes(h_disp, "big")
            lz = 256 - h_int.bit_length() if h_int else 256
            if lz >= self.share_zero_bits:
                self.accepted_shares.append({
                    "worker": worker, "job_id": job_id, "nonce": nonce_hex,
                    "version": ver_hex, "leading_zeros": lz, "hash": h_disp.hex(),
                })
                self._send(conn, {"id": rid, "result": True, "error": None})
            else:
                self.rejected_shares.append({"reason": "low_diff", "lz": lz, "need": self.share_zero_bits})
                self._send(conn, {"id": rid, "result": False, "error": [23, "Low difficulty share", None]})
        else:
            self._send(conn, {"id": rid, "result": None, "error": [20, f"Unknown method {method}", None]})
