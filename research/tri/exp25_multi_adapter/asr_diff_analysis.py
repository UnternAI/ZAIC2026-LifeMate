import collections
import json
import re
import sys
from pathlib import Path

DIFF_RE = re.compile(r"s\d+=\[([^|\]]*)\|([^\]]*)\]")
BLOCK_RE = re.compile(r"<user_speech>\s*main: (.*?)\n(?:alt_whisper: (.*?)\n)?diff: (.*?)\n</user_speech>", re.S)


ARMS = ("v75", "en3b")


def norm(s):
    return " ".join(PUNCT.sub(" ", (s or "").lower()).split())


def has(seg, text):
    seg = norm(seg)
    return bool(seg) and f" {seg} " in f" {norm(text)} "


def segments(block_diff):
    return [(m.strip(), a.strip()) for m, a in DIFF_RE.findall(block_diff) if m.strip() != a.strip()]


def arm_view(tr):
    thinks, sent = [], []
    for rd in tr["rounds"]:
        a = next((m for m in rd.get("new_messages") or [] if m.get("role") == "assistant"), {})
        thinks.append(a.get("reasoning_content") or "")
        for c in a.get("tool_calls") or []:
            fn = c.get("function", c)
            args = fn.get("arguments")
            sent.append(args if isinstance(args, str) else json.dumps(args, ensure_ascii=False))
        if a.get("content"):
            sent.append(a["content"])
    return "\n".join(thinks), "\n".join(sent)


def sft_rows(path):
    out = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        pr = "".join(t for t, f in r["segments"] if not f)
        co = "".join(t for t, f in r["segments"] if f)
        last = pr.rsplit("<|im_start|>user\n", 1)[-1]
        if "<user_speech>" not in last:
            continue
        th, _, act = co.partition("</think>")
        key = (r["id"], pr.count("<|im_start|>assistant"), norm(last[:3000]), norm(act))
        out[key] = (last, th.strip(), act)
    return out


if __name__ == "__main__":
    main()
