"""SessionStart hook: inject latest verified JTechAI iteration summary."""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> None:
    try:
        sys.stdin.read()
        hist = Path(__file__).resolve().parents[2] / "jtech_unified_v40" / "iterations" / "history.jsonl"
        if not hist.exists():
            print("{}")
            return
        lines = [ln.strip() for ln in hist.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            print("{}")
            return
        rec = json.loads(lines[-1])
        it = rec.get("iteration", "unknown")
        ta = rec.get("track_a_btc", {})
        msg = (
            f"JTechAI latest receipt: {it} | BTC 1T={ta.get('mh_s_1t', '?')} MH/s, "
            f"MT={ta.get('mh_s_mt', '?')} MH/s | Use native ARM64 .venv Python."
        )
        print(json.dumps({"injectSteps": [{"systemMessage": {"systemMessage": msg}}]}))
    except Exception:
        print("{}")


if __name__ == "__main__":
    main()
