from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import modules.datagen.checks.teacher as TE
import modules.datagen.checks.thinking.step as S
import modules.datagen.checks.thinking.temporal as T
from modules.agent.v75.spoken import to_spoken
from modules.datagen.checks.thinking.closing import closing_key

MSG = re.compile(r"<\|im_start\|>(system|user|assistant)\n(.*?)(?:<\|im_end\|>|\Z)", re.S)
CALL = re.compile(r"<function=([^>]+)>(.*?)</function>", re.S)
PARAM = re.compile(r"<parameter=([^>]+)>\n?(.*?)\n?</parameter>", re.S)
RESP = re.compile(r"<tool_response>\n?(.*?)\n?</tool_response>", re.S)
TOOLS = re.compile(r"<tools>\n(.*?)\n</tools>", re.S)
THINK_END = "</think>"
PREAMBLE_END = "</IMPORTANT>\n\n"


def system_text(content: str) -> str:

    if content.startswith("# Tools") and PREAMBLE_END in content:
        return content.split(PREAMBLE_END, 1)[1]
    return content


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


def grade(row: dict, hints: tuple[str, ...], texts: list[str] | None = None) -> dict:

    segments = row["segments"]
    if (len(segments) == 3 and [s[1] for s in segments] == [0, 0, 1]
            and segments[0][0].endswith("<think>\n") and segments[1][0] == "\n</think>"
            and segments[2][0].startswith("\n\n")):
        return {"key": row.get("key") or row["id"], "kind": row["behaviour"], "passed": None,
                "reasons": [], "closing": "", "masked_at_solve": True}
    prompt, target = row["segments"][0][0], row["segments"][-1][0]
    reasoning, action = target.split(THINK_END, 1)
    action = action.replace("<|im_end|>", "").strip()
    msgs = [{"role": role, "content": content} for role, content in MSG.findall(prompt)]
    system = msgs[0]["content"] if msgs and msgs[0]["role"] == "system" else ""
    found = TOOLS.search(system)
    tools = [json.loads(x) for x in found.group(1).splitlines() if x.strip()] if found else []
    if msgs and msgs[0]["role"] == "system":
        msgs[0]["content"] = system_text(system)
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

    hidden = S.leak_words(" ".join([*texts, *(to_spoken(t) for t in texts)]), "\n".join(m["content"] for m in msgs)) if texts else None
    sel = S.select_step(
        kind=kind, gold=gold, later_gold=None, specs=specs, visible=visible, reasoning=reasoning, calls=native,
        user_text=user_text, language_policy="english", last_user=last_user, results_after_user=results, hints=hints,
        hidden_words=hidden,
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
    ext = T.uses_ext_resolver(visible) if hasattr(T, "uses_ext_resolver") else None
    temporal = T.check_teacher_response(visible, reasoning, native) if native else None
    if temporal is not None and temporal.status.value == "fail":
        reasons.append("temporal_fail")
    used = sorted({w.lower() for w in S.WORD_RE.findall(reasoning)} & set(hidden or ())) if "asr_leak" in reasons else []
    return {"key": row.get("key") or row["id"], "kind": kind, "passed": not reasons, "reasons": reasons, "ext_resolver": ext,
            "closing": closing_key(reasoning), "hidden_words_used": used, "hidden_words_checked": hidden is not None,
            "temporal": temporal.status.value if temporal is not None else "n/a", "temporal_observed": (temporal.observed if temporal is not None else "")[:300],
            "time_steps": len(T.IR_RE.findall(reasoning)) if hasattr(T, "IR_RE") else None,
            "thinking_chars": len(reasoning.strip()), "example": reasoning.strip()[:300].replace("\n", " ") if reasons else ""}


def quantiles(values: list[int]) -> dict:
    values = sorted(values)
    pick = lambda p: values[min(len(values) - 1, int(p * len(values)))] if values else 0
    return {"p10": pick(0.1), "p50": pick(0.5), "p90": pick(0.9), "max": values[-1] if values else 0}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rows", required=True, type=Path)
    ap.add_argument("--prompt-file", action="append", default=[], type=Path)
    ap.add_argument("--reference", type=Path, help="json {row key: [clean transcript of the request, of each earlier user turn]}")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--summary", required=True, type=Path)
    args = ap.parse_args()
    hints = tuple(p.read_text(encoding="utf-8") for p in args.prompt_file) + closing_hints()
    reference = json.loads(args.reference.read_text(encoding="utf-8")) if args.reference else {}
    verdicts = []
    for line in args.rows.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            verdicts.append(grade(row, hints, reference.get(row.get("key") or row["id"])))
    skipped = [v for v in verdicts if v.get("masked_at_solve")]
    all_verdicts = verdicts
    verdicts = [v for v in verdicts if not v.get("masked_at_solve")]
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
        "rows": len(all_verdicts),
        "passed": sum(passed.values()),
        "failed": len(verdicts) - sum(passed.values()),
        "by_kind": {k: {"passed": passed[k], "rows": total[k]} for k in sorted(total)},
        "reasons": dict(reasons.most_common()),
        "reasons_by_kind": {k: dict(v) for k, v in by_kind.items()},
        "resolver": {"rows_graded_with_the_asr_aod_resolver": sum(1 for v in verdicts if v["ext_resolver"]), "rows": len(verdicts)},
        "hidden_words": {"rows_checked": sum(1 for v in verdicts if v["hidden_words_checked"]),
                         "used": [{"key": v["key"], "words": v["hidden_words_used"]} for v in verdicts if v["hidden_words_used"]][:60]},
        "time_check": dict(Counter(v["temporal"] for v in verdicts)),
        "time_derivations": {"rows_with_one": sum(1 for v in verdicts if v["time_steps"]), "derivations": sum(v["time_steps"] or 0 for v in verdicts)},
        "time_check_not_passed": [{"key": v["key"], "status": v["temporal"], "observed": v["temporal_observed"]} for v in verdicts if v["temporal"] not in ("pass", "n/a")][:40],
        "examples": examples,
        "thinking_chars": {k: quantiles([v["thinking_chars"] for v in verdicts if v["kind"] == k]) for k in sorted(total)},
    }
    if skipped:
        skipped_kinds = Counter(v["kind"] for v in skipped)
        summary["masked_at_solve"] = {"rows": len(skipped), "by_kind": dict(skipped_kinds)}
        for kind, count in skipped_kinds.items():
            item = summary["by_kind"].setdefault(kind, {"passed": 0, "rows": 0})
            item["rows"] += count
            item["masked_at_solve"] = count
    lines = []
    for v in all_verdicts:
        item = {k: v[k] for k in ("key", "kind", "passed", "reasons", "closing")}
        if v.get("masked_at_solve"):
            item["masked_at_solve"] = True
        lines.append(json.dumps(item, ensure_ascii=False) + "\n")
    args.out.write_text("".join(lines), encoding="utf-8")
    args.summary.write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("rows", "passed", "failed", "by_kind", "reasons")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
