from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Literal

SourceKind = Literal["r3", "asr", "text"]

OPEN = "<|im_start|>assistant\n<think>\n"
USER_TURN = re.compile(r"<\|im_start\|>user\n(?!<tool_response>)")
ASR_TAG = re.compile(r"<user_speech(?:\s+turn=\"history\")?>")
FUNCTION_NAMES = re.compile(r"<function=([^>\n]+)>")


def split_sft_row(row: dict) -> tuple[str, str, str] | None:

    full = "".join(s for s, _ in row["segments"])
    i = full.rfind(OPEN)
    if i < 0 or "</think>" not in full[i:]:
        return None
    prompt, rest = full[: i + len(OPEN)], full[i + len(OPEN) :]
    th, act = rest.split("</think>", 1)
    return prompt, th.strip(), act


def classify_source(
    row: dict,
    prompt: str,
    *,
    fix_user_speech: bool = False,
) -> SourceKind:
    if row["id"].startswith("r3_"):
        return "r3"
    if fix_user_speech:
        return "asr" if _prompt_has_packaged_speech(prompt) else "text"
    first = prompt.split("<|im_start|>user", 1)[1][:4000] if "<|im_start|>user" in prompt else ""
    return "asr" if "<user_speech>" in first else "text"


def _prompt_has_packaged_speech(prompt: str) -> bool:
    for m in USER_TURN.finditer(prompt):
        start = m.end()
        end = prompt.find("<|im_end|>", start)
        chunk = prompt[start:end] if end >= 0 else prompt[start:]
        if ASR_TAG.search(chunk):
            return True
    return False


def is_hammer_row(action: str, train_tool_names: set[str]) -> bool:

    names = FUNCTION_NAMES.findall(action)
    return bool(names) and all(n not in train_tool_names for n in names)


def _tool_names_from_catalog_object(cat: object) -> set[str]:
    if not isinstance(cat, dict):
        raise ValueError("catalog must be a JSON object")
    apps = cat.get("apps")
    if not isinstance(apps, list):
        raise ValueError('catalog must have "apps" as a list')
    names: set[str] = set()
    for i, app in enumerate(apps):
        if not isinstance(app, dict):
            raise ValueError(f"apps[{i}] must be an object")
        tools = app.get("tools")
        if not isinstance(tools, list):
            raise ValueError(f'apps[{i}] must have "tools" as a list')
        for j, tool in enumerate(tools):
            if not isinstance(tool, dict):
                raise ValueError(f"apps[{i}].tools[{j}] must be an object")
            name = tool.get("name")
            if not isinstance(name, str):
                raise ValueError(f'apps[{i}].tools[{j}] must have string "name"')
            names.add(name)
    if not names:
        raise ValueError("catalog has no tool names")
    return names


def load_train_tool_names(catalog_path: Path) -> set[str]:
    text = catalog_path.read_text(encoding="utf-8")
    return _tool_names_from_catalog_object(json.loads(text))


def count_rows(
    rows: list[dict],
    *,
    fix_user_speech: bool = False,
    train_tool_names: set[str] | None = None,
    detect_hammer: bool = False,
) -> dict[str, int]:
    out: dict[str, int] = {
        "rows": 0,
        "r3": 0,
        "hammer": 0,
        "text": 0,
        "asr_all": 0,
        "asr_train": 0,
    }
    for row in rows:
        out["rows"] += 1
        sp = split_sft_row(row)
        if sp is None:
            out["unparsed"] = out.get("unparsed", 0) + 1
            continue
        prompt, _th, act = sp
        kind = classify_source(row, prompt, fix_user_speech=fix_user_speech)
        if kind == "r3":
            out["r3"] += 1
            continue
        if detect_hammer and train_tool_names is not None and is_hammer_row(act, train_tool_names):
            out["hammer"] += 1
            continue
        if kind == "asr":
            out["asr_all"] += 1
            out["asr_train"] += 1
        elif kind == "text":
            out["text"] += 1
    return out


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Count SFT row source kinds (train text vs ASR).")
    ap.add_argument("--input", type=Path, required=True, help="SFT jsonl (v5d-style segments)")
    ap.add_argument(
        "--fix-user-speech",
        action="store_true",
        help="Detect <user_speech> and <user_speech turn=\"history\"> in all user turns (not 4k window).",
    )
    ap.add_argument(
        "--tools-catalog",
        type=Path,
        help="train_tools_catalog.json; Hammer rows excluded from asr_train (audit_sft rule).",
    )
    ap.add_argument(
        "--data-root",
        type=Path,
        help="Data root; uses train/train_tools_catalog.json when --tools-catalog omitted.",
    )
    args = ap.parse_args(argv)
    hammer_requested = args.tools_catalog is not None or args.data_root is not None
    if args.tools_catalog is not None:
        catalog = args.tools_catalog
    elif args.data_root is not None:
        catalog = args.data_root / "train" / "train_tools_catalog.json"
    else:
        catalog = None

    tool_names: set[str] | None = None
    detect_hammer = False
    if hammer_requested:
        assert catalog is not None
        if not catalog.is_file():
            print(f"error: tools catalog not found or not a file: {catalog}", file=sys.stderr)
            return 1
        try:
            tool_names = load_train_tool_names(catalog)
        except OSError as exc:
            print(f"error: cannot read tools catalog {catalog}: {exc}", file=sys.stderr)
            return 1
        except json.JSONDecodeError as exc:
            print(f"error: invalid JSON in tools catalog {catalog}: {exc}", file=sys.stderr)
            return 1
        except ValueError as exc:
            print(f"error: invalid tools catalog {catalog}: {exc}", file=sys.stderr)
            return 1
        detect_hammer = True

    counts = count_rows(
        _read_jsonl(args.input),
        fix_user_speech=args.fix_user_speech,
        train_tool_names=tool_names,
        detect_hammer=detect_hammer,
    )
    if not hammer_requested:
        counts["hammer_note"] = (
            "hammer not detected without --tools-catalog or --data-root; asr_train equals asr_all"
        )
    print(json.dumps(counts, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
