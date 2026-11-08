from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path

from forge_render import REPO, load_tokenizer, make_row, render_prompt


def h(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--msg-log", type=Path, required=True)
    ap.add_argument("--sft", type=Path, default=SFT)
    a = ap.parse_args()

    logs = [json.loads(l) for l in open(a.msg_log, encoding="utf-8")]
    ids = {r["id"] for r in logs}
    index = collections.defaultdict(dict)
    for line in open(a.sft, encoding="utf-8"):
        r = json.loads(line)
        if r["id"] in ids and "<user_speech>" not in r["segments"][0][0]:
            index[r["id"]][h(r["segments"][0][0])] = r
    tok = load_tokenizer()

    c = collections.Counter()
    bad = []
    for rec in logs:
        rounds = rec["rounds"]
        for k, rd in enumerate(rounds):
            c["rounds"] += 1
            p = render_prompt(tok, rd["messages"], rd["tools"])
            row = index[rec["id"]].get(h(p))
            if row is None:
                c["prompt_miss"] += 1
                bad.append({"id": rec["id"], "round": rd["round"], "what": "prompt"})
                continue
            c["prompt_ok"] += 1
            segs = row["segments"]
            if len(segs) == 2:
                think, sep, rest = segs[1][0].partition("\n</think>\n\n")
                reasoning = think if sep else None
            else:
                reasoning, rest = None, segs[2][0].removeprefix("\n\n")
            if k + 1 < len(rounds):
                nxt = rounds[k + 1]["messages"][len(rd["messages"])]
                calls = [(t["function"]["name"], t["function"]["arguments"]) for t in nxt.get("tool_calls") or []]
                content = nxt.get("content") or ""
            else:
                calls, content = None, rest.removesuffix("<|im_end|>")
            try:
                mine = make_row(tok, rec["id"], rd["messages"], rd["tools"], content, calls, reasoning)["segments"]
            except ValueError as e:
                c["target_error"] += 1
                bad.append({"id": rec["id"], "round": rd["round"], "what": f"target_error {e}"})
                continue
            if [s[0] for s in mine] == [s[0] for s in segs] and [s[1] for s in mine] == [s[1] for s in segs]:
                c["target_ok"] += 1
            else:
                c["target_miss"] += 1
                bad.append({"id": rec["id"], "round": rd["round"], "what": "target",
                            "mine": mine[-1][0][-200:], "row": segs[-1][0][-200:]})
    print(json.dumps(dict(c), indent=1))
    for b in bad[:5]:
        print(json.dumps(b, ensure_ascii=False)[:600])


if __name__ == "__main__":
    main()
