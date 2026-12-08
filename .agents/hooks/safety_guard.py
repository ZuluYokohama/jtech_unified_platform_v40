"""PreToolUse hook: protect append-only history/kernels and block emulated AMD64 Python."""
from __future__ import annotations

import json
import re
import sys

DESTRUCTIVE_RE = re.compile(
    r"(?:^|[;\s|&])(?:rm|del|erase|Remove-Item|Clear-Content|Set-Content|truncate|Out-File\b(?![^;|]*-Append))\b",
    re.IGNORECASE,
)
REDIRECT_OVERWRITE_RE = re.compile(r"(?<![>])>(?!>)\s*[^\s]*(?:history\.jsonl|\.kmx)", re.IGNORECASE)
PROTECTED_TARGET_RE = re.compile(r"(?:history\.jsonl|\.kmx\b)", re.IGNORECASE)
AMD64_PY_RE = re.compile(r"C:\\\\?Python314(?:\\python\.exe)?", re.IGNORECASE)
VNV_SCRIPT_RE = re.compile(r"(?:run_iteration_loop\.py|qualify_zenbook)", re.IGNORECASE)


def main() -> None:
    try:
        payload = json.loads(sys.stdin.read() or "{}")
        cmd = str(payload.get("toolCall", {}).get("args", {}).get("CommandLine", ""))
        if PROTECTED_TARGET_RE.search(cmd) and (
            DESTRUCTIVE_RE.search(cmd) or REDIRECT_OVERWRITE_RE.search(cmd)
        ):
            print(json.dumps({
                "decision": "deny",
                "reason": "Protected append-only iterations/history.jsonl or certified .kmx kernel file.",
            }))
            return
        if AMD64_PY_RE.search(cmd) and VNV_SCRIPT_RE.search(cmd):
            print(json.dumps({
                "decision": "deny",
                "reason": "C:\\Python314 is emulated AMD64; use jtech_unified_v40\\.venv\\Scripts\\python.exe (native ARM64).",
            }))
            return
        print(json.dumps({"decision": "allow"}))
    except Exception:
        print(json.dumps({"decision": "allow"}))


if __name__ == "__main__":
    main()
