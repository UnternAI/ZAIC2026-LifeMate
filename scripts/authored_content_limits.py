from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

ISO_DATE = re.compile(r"^\d{4}-\d\d-\d\d")


def _obj(value):
    return json.loads(value) if isinstance(value, str) else value


def nfc(text) -> str:
    return unicodedata.normalize("NFC", str(text)).lower()


def measure(sessions: list[dict], kinds: dict[str, str], display: dict[str, str]) -> dict:
    free = copied = message = writes3 = named = 0
    for s in sessions:
        request = nfc(s["audio_text"])
        calls = [c for c in (_obj(s.get("label")) or {}).get("tool_calls") or () if not str(c.get("name", "")).startswith("sys.")]
        has_message = False
        for call in calls:
            for arg, value in (_obj(call.get("arguments")) or {}).items():
                if not isinstance(value, str):
                    continue
                has_message = has_message or (arg in MESSAGE_ARGS and len(value.split()) >= 3)
                if len(re.findall(r"\w+", nfc(value))) >= 4 and not ISO_DATE.match(value):
                    free += 1
                    copied += nfc(value) in request
        message += has_message
        writes3 += sum(1 for c in calls if kinds.get(c["name"]) == "write") >= 3
        said = f" {bare(s['audio_text'])} "
        installed = (_obj(s.get("context")) or {}).get("installed_apps") or {}
        named += any(len(bare(display[a])) >= 3 and f" {bare(display[a])} " in said for a in installed if display.get(a))
    n = len(sessions)
    pct = lambda a, b: round(100 * a / b, 1) if b else None
    return {
        "sessions": n,
        "free_text_values": free,
        "free_text_copied_pct": pct(copied, free),
        "sessions_with_message_value_pct": pct(message, n),
        "sessions_with_3plus_writes_pct": pct(writes3, n),
        "request_says_installed_app_name_pct": pct(named, n),
    }


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
