from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import modules.datagen.checks.teacher as TE
import modules.datagen.checks.thinking.step as S
import modules.datagen.checks.thinking.temporal as T

MSG = re.compile(r"<\|im_start\|>(system|user|assistant)\n(.*?)(?:<\|im_end\|>|\Z)", re.S)
CALL = re.compile(r"<function=([^>]+)>(.*?)</function>", re.S)
PARAM = re.compile(r"<parameter=([^>]+)>\n?(.*?)\n?</parameter>", re.S)
RESP = re.compile(r"<tool_response>\n?(.*?)\n?</tool_response>", re.S)
TOOLS = re.compile(r"<tools>\n(.*?)\n</tools>", re.S)
THINK_END = "</think>"


def parse_calls(action: str) -> list[dict]:
    out = []
    for name, body in CALL.findall(action):
        args = {}
        for key, value in PARAM.findall(body):
            try:
                args[key] = json.loads(value)
            except Exception:
                args[key] = value
        out.append({"name": name.strip(), "arguments": args})
    return out


def closing_hints() -> tuple[str, ...]:

    for module, name in (("modules.datagen.checks.teacher", "CLOSING_SENTENCES"), ("modules.datagen.agents.prompts.rules", "CLOSING_SENTENCES")):
        try:
            value = getattr(__import__(module, fromlist=[name]), name)
        except (ImportError, AttributeError):
            continue
        return tuple(value)
    return ()


def grade(row: dict, hints: tuple[str, ...]) -> dict:
    prompt, target = row["segments"][0][0], row["segments"][-1][0]
    reasoning, action = target.split(THINK_END, 1)
    action = action.replace("<|im_end|>", "").strip()
    msgs = [{"role": role, "content": content} for role, content in MSG.findall(prompt)]
    system = msgs[0]["content"] if msgs and msgs[0]["role"] == "system" else ""
    found = TOOLS.search(system)
    tools = [json.loads(x) for x in found.group(1).splitlines() if x.strip()] if found else []
    specs = {t["function"]["name"]: t["function"] for t in tools}
    visible = "\n".join(m["content"] for m in msgs) + json.dumps(tools, ensure_ascii=False)
    users = [(i, m["content"]) for i, m in enumerate(msgs) if m["role"] == "user"]
    real = [(i, c) for i, c in users if not c.lstrip().startswith("<tool_response>")]
    last_i, last_user = real[-1] if real else (None, "")
    results = [body for i, c in users if last_i is not None and i > last_i for body in RESP.findall(c)]
    user_text = "\n".join(c for _, c in users)
    kind = row["behaviour"]
    calls = parse_calls(action)
    gold = calls[0] if calls else None
    native = [
        {"id": f"c{i}", "type": "function", "function": {"name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)}}
        for i, c in enumerate(calls)
    ]
    sel = S.select_step(
        kind=kind, gold=gold, later_gold=None, specs=specs, visible=visible, reasoning=reasoning, calls=native,
        user_text=user_text, language_policy="english", last_user=last_user, results_after_user=results, hints=hints,
    )
    reasons = list(sel.reasons)
    if TE.protocol_terms(reasoning, visible):
        reasons.append("protocol_words")
    if TE.eval_talk(reasoning, visible):
        reasons.append("eval_talk")
    if TE.hint_talk(reasoning, visible):
        reasons.append("hint_talk")
    if TE.parallel_talk(reasoning, visible):
        reasons.append("parallel_talk")
    closing = TE.closing_sentence(reasoning)
    if kind in ("stop", "no_call") and (TE.CLOSING_TEMPLATE.match(closing) or TE.is_closing_template(closing)):
        reasons.append("closing_template")
    if kind in ("stop", "no_call") and not action:
        reasons.append("no_answer_text")
    if native and T.check_teacher_response(visible, reasoning, native).status.value == "fail":
        reasons.append("temporal_fail")
    return {"key": row.get("key") or row["id"], "kind": kind, "passed": not reasons, "reasons": reasons,
            "thinking_chars": len(reasoning.strip()), "example": reasoning.strip()[:300].replace("\n", " ") if reasons else ""}


def quantiles(values: list[int]) -> dict:
    values = sorted(values)
    pick = lambda p: values[min(len(values) - 1, int(p * len(values)))] if values else 0
    return {"p10": pick(0.1), "p50": pick(0.5), "p90": pick(0.9), "max": values[-1] if values else 0}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rows", required=True, type=Path)
    ap.add_argument("--prompt-file", action="append", default=[], type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--summary", required=True, type=Path)
    args = ap.parse_args()
    hints = tuple(p.read_text(encoding="utf-8") for p in args.prompt_file) + closing_hints()
    verdicts = [grade(json.loads(line), hints) for line in args.rows.read_text(encoding="utf-8").splitlines() if line.strip()]
    total, passed, reasons = Counter(), Counter(), Counter()
    by_kind: dict[str, Counter] = {}
    examples: dict[str, list[str]] = {}
    for v in verdicts:
        total[v["kind"]] += 1
        passed[v["kind"]] += v["passed"]
        for r in v["reasons"]:
            name = r.split(":")[0]
            reasons[name] += 1
            by_kind.setdefault(name, Counter())[v["kind"]] += 1
            if len(examples.setdefault(name, [])) < 3:
                examples[name].append(v["example"])
    summary = {
        "checker": getattr(TE, "CHECKER_ID", "?"),
        "language_policy": "english",
        "hint_texts": [p.name for p in args.prompt_file] + (["checker closing sentences"] if closing_hints() else []),
        "rows": len(verdicts),
        "passed": sum(passed.values()),
        "failed": len(verdicts) - sum(passed.values()),
        "by_kind": {k: {"passed": passed[k], "rows": total[k]} for k in sorted(total)},
        "reasons": dict(reasons.most_common()),
        "reasons_by_kind": {k: dict(v) for k, v in by_kind.items()},
        "examples": examples,
        "thinking_chars": {k: quantiles([v["thinking_chars"] for v in verdicts if v["kind"] == k]) for k in sorted(total)},
    }
    args.out.write_text("".join(json.dumps({k: v[k] for k in ("key", "kind", "passed", "reasons")}, ensure_ascii=False) + "\n" for v in verdicts), encoding="utf-8")
    args.summary.write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("rows", "passed", "failed", "by_kind", "reasons")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
