from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ID_HEAD = "lmgen-c2-"


CALL_LINE = re.compile(r"(?m)^\s+(?:\d+\.|call) ([A-Za-z0-9_.]+)\(")


def protocol_identity() -> bytes:

    sources = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in PRODUCERS}
    return json.dumps({"schema": "authored-audit-full-input-v2", "producers": sources,
                       "workflow": hashlib.sha256(PROTOCOL.read_bytes()).hexdigest()}, sort_keys=True).encode()


def audit_sha(text: str) -> str:

    return hashlib.sha256(protocol_identity() + b"\0" + text.rstrip().encode("utf-8")).hexdigest()


def validate_binding(export: Path, audit: Path) -> None:
    path = audit / "binding.json"
    if not path.is_file() or json.loads(path.read_text(encoding="utf-8")) != source_binding(export):
        raise SystemExit("audit binding missing or sources/protocol changed; rebuild digest before judging/merging")


def tool_lines(item: dict, tools: dict[str, dict], block: str = "") -> list[str]:

    names = []
    calls = list((item.get("label") or {}).get("tool_calls") or ())
    for turn in item.get("history") or ():
        calls += list(turn.get("tool_calls") or ())
    names += [c.get("name") for c in calls]
    names += [(c.get("arguments") or {}).get("tool_name") for c in calls if c.get("name") == "sys.ask_missing_info"]
    names += re.findall(r"(?m)^\s+\d+\. ASKS the user for .* of ([A-Za-z0-9_.]+)$", block)
    names += CALL_LINE.findall(block)
    out = []
    for name in dict.fromkeys(n for n in names if n in tools):
        params = tools[name].get("parameters") or {}
        required = set(params.get("required") or ())
        shown = ", ".join(
            f"{k}{'*' if k in required else ''}" + (f" (one of {', '.join(map(str, v['enum']))})" if v.get("enum") else "")
            for k, v in (params.get("properties") or {}).items()
        )
        out.append(f"  {name}({shown})")
    return (["parameters of the tools called (* = required; a tool has no other parameter):"] + out) if out else []


def speech_lines(item: dict) -> list[str]:
    lines, k = ["speech as the assistant reads it:"], 0
    for turn in item.get("history") or ():
        if turn.get("role") == "user":
            k += 1
            lines.append(f"  earlier user turn {k}:")
            lines += ["    " + x for x in str(turn.get("asr_text") or "").splitlines()]
    lines.append("  the request:")
    return lines + ["    " + x for x in str(item["asr_text"]).splitlines()]


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
