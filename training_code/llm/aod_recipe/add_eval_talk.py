from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def jl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--run", action="append", required=True, help="name=samples_all.jsonl::packet_dir::diag_in.jsonl")
    ap.add_argument("--reused", type=Path)
    ap.add_argument("--checker-root", type=Path, default=ROOT)
    a = ap.parse_args(argv)
    sys.path.insert(0, str(a.checker_root))
    import modules.datagen.checks.teacher as TC

    report = {}
    for spec in a.run:
        name, rest = spec.split("=", 1)
        run, pkt, src = (Path(x) for x in rest.split("::"))
        hits = {}
        for s in jl(run):
            if s.get("error") or not s.get("response"):
                continue
            r = (s["response"]["choices"][0]["message"].get("reasoning_content") or "").strip()
            if TC.EVAL_TALK.search(r):
                hits[(s["key"], str(s["attempt"]))] = r
        keys = {k for k, _ in hits}
        vis = {}
        for q in jl(pkt / "requests.jsonl"):
            if q["key"] in keys:
                b = q["body"]
                vis[q["key"]] = "\n".join(m.get("content") or "" for m in b["messages"]) + json.dumps(b["tools"], ensure_ascii=False)
        fire = {ka for ka, r in hits.items() if TC.eval_talk(r, vis.get(ka[0], ""))}
        dst = a.out / f"regrade_ext_{name}" / "diag.jsonl"
        dst.parent.mkdir(parents=True, exist_ok=True)
        c = collections.Counter()
        with open(dst, "w", encoding="utf-8", newline="\n") as fo:
            for d in jl(src):
                if not d.get("error") and (d["key"], str(d["attempt"])) in fire and "eval_talk" not in d["now"]:
                    was_pass = not d["now"] or d["now"] == ["closing_template"]
                    d["now"] = d["now"] + ["eval_talk"]
                    c["eval_talk added"] += 1
                    c["... on an attempt that passed (or only failed closing_template)"] += was_pass
                fo.write(json.dumps(d, ensure_ascii=False) + "\n")
        report[name] = {"attempts with a phrase": len(hits), "gate fires (phrase not in input)": len(fire), **c}
        print(name, report[name], flush=True)
    if a.reused:
        kept = drop = 0
        with open(a.out / "reused_old_rc3.jsonl", "w", encoding="utf-8", newline="\n") as fo, open(a.reused, encoding="utf-8") as fi:
            for line in fi:
                if not line.strip():
                    continue
                if TC.EVAL_TALK.search(json.loads(line).get("reasoning") or ""):
                    drop += 1
                    continue
                kept += 1
                fo.write(line if line.endswith("\n") else line + "\n")
        report["reused_old"] = {"kept": kept, "dropped (eval_talk)": drop}
    (a.out / "rediag_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
