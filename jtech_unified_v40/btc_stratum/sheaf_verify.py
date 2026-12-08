#!/usr/bin/env python3
"""
Cryptographic HMAC-SHA256 hash-chained audit ledger (`sheaf_verify.Ledger`)
for distributed Track A work-slice dispatch and Stratum V1 share receipts.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import time
from pathlib import Path
from typing import Any


class Ledger:
    """Chained HMAC-SHA256 ledger over distributed fleet events."""

    GENESIS_HMAC = "0" * 64

    def __init__(self, secret_key: bytes = b"jtech-sheaf-v44-dev-key") -> None:
        if isinstance(secret_key, str):
            secret_key = secret_key.encode("utf-8")
        self._key = bytes(secret_key)
        self.events: list[dict[str, Any]] = []

    @staticmethod
    def _canonical_json(payload: dict[str, Any]) -> str:
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))

    def _compute_tag(self, seq: int, kind: str, prev_hmac: str, payload_json: str) -> str:
        msg = f"{seq}|{kind}|{prev_hmac}|{payload_json}".encode("utf-8")
        return hmac.new(self._key, msg, hashlib.sha256).hexdigest()

    def append_event(self, kind: str, payload: dict[str, Any]) -> dict[str, Any]:
        seq = len(self.events)
        prev_hmac = self.events[-1]["hmac_sha256"] if self.events else self.GENESIS_HMAC
        payload_copy = json.loads(self._canonical_json(payload))
        payload_json = self._canonical_json(payload_copy)
        tag = self._compute_tag(seq, kind, prev_hmac, payload_json)
        entry = {
            "seq": seq,
            "ts": round(time.time(), 6),
            "kind": kind,
            "prev_hmac": prev_hmac,
            "payload": payload_copy,
            "hmac_sha256": tag,
        }
        self.events.append(entry)
        return entry

    def verify_chain(self) -> tuple[bool, int, str | None]:
        prev = self.GENESIS_HMAC
        for idx, entry in enumerate(self.events):
            if entry.get("seq") != idx:
                return False, idx, f"seq mismatch: expected {idx}, got {entry.get('seq')}"
            if entry.get("prev_hmac") != prev:
                return False, idx, f"prev_hmac broken at seq={idx}"
            payload_json = self._canonical_json(entry.get("payload", {}))
            expected_tag = self._compute_tag(idx, str(entry.get("kind", "")), prev, payload_json)
            actual_tag = str(entry.get("hmac_sha256", ""))
            if not hmac.compare_digest(actual_tag, expected_tag):
                return False, idx, f"hmac_sha256 mismatch at seq={idx}"
            prev = actual_tag
        return True, len(self.events), None

    def export_jsonl(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as fh:
            for ev in self.events:
                fh.write(json.dumps(ev, sort_keys=True) + "\n")
