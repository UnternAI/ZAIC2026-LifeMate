from __future__ import annotations

import json
import re
from collections import defaultdict

from modules.datagen.sources.asr.base import parse_block
from modules.datagen.sources.asr.base import to_spoken
from modules.datagen.contracts.native import Contract
from modules.datagen.checks.episode import ASK
from modules.datagen.checks.episode import make_result
from modules.datagen.checks.episode import tool_map
from modules.datagen.checks.episode.provenance import speech_texts

NAME = "REFERENCE_MATCH"
TAG = "reference_match"


class ReadEvidence(Contract):
    call: dict
    result: dict


class ReferenceMatch(Contract):
    tool: str
    param: str
    reads: tuple[ReadEvidence, ...]
    world_rows: tuple[dict, ...]


def applicable(case, rollout, ctx) -> bool:
    if case.kind != "c2":
        return False
    if TAG in getattr(case, "tags", ()):
        return True


    if case.gold.behaviour != "ask" or not getattr(case, "author_sha", None):
        return False
    notes = ctx.blobs.get_json(case.author_sha)
    return notes.get("construction", {}).get("ask", {}).get("kind") == "ambiguous_ref"


def _index_rows(rows):
    found = {}
    for row in rows:
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("id"), str)
            or not row["id"]
        ):
            return None
        key = row["id"]
        if key in found and row != found[key]:
            return None
        found[key] = row
    return found


def _rows(reads, tools, app, collection):
    rows = []
    for call, result in reads:
        name = call.get("name", "")
        if name.partition(".")[0] != app or tools.get(name, {}).get("kind") != "read":
            continue
        if (
            not isinstance(result, dict)
            or result.get("ok") is False
            or collection not in result
        ):
            continue
        if not isinstance(result[collection], list):
            return None
        rows.extend(result[collection])
    return _index_rows(rows)


def _matches(text: str, rows: dict) -> tuple[str, ...] | None:
    match = ACTION.match(to_spoken(text))
    if not match:
        return None
    reference = POLITE_END.sub("", match.string[match.end() :])
    values = defaultdict(set)
    for uid, row in rows.items():
        for key, value in row.items():
            if key != "id" and isinstance(value, str) and (phrase := to_spoken(value)):
                values[phrase].add(uid)
    interpretations = set()
    if reference in values:
        interpretations.add(tuple(sorted(values[reference])))
    words = reference.split()
    for i in range(1, len(words)):
        first, second = " ".join(words[:i]), " ".join(words[i:])
        if first in values and second in values:
            interpretations.add(tuple(sorted(values[first] & values[second])))
    return next(iter(interpretations)) if len(interpretations) == 1 else None


def _asr_matches(case, ctx, rows):
    block = speech_texts(case, "asr", ctx).get(case.public.utterance.audio)
    if not block:
        return None
    hypotheses = parse_block(block)
    return {source: _matches(text, rows) for source, text in hypotheses.items()}


def _visible_reads(messages, tools, app):

    pending = None
    for message in messages:
        role = message.get("role")
        if role == "assistant":
            calls = message.get("tool_calls") or ()
            pending = calls[0]["function"] if len(calls) == 1 else None
        elif role == "tool" and pending:
            name = pending.get("name", "")
            if (
                name.partition(".")[0] == app
                and tools.get(name, {}).get("kind") == "read"
            ):
                yield pending, json.loads(message["content"])
            pending = None


def _decision(call, target, behaviour, matched):
    name, args = call.get("name"), call.get("arguments", {})
    if behaviour == "ask":
        return name == ASK and args == {
            "tool_name": target.tool,
            "params": [target.param],
        }
    return (
        name == target.tool
        and len(matched) == 1
        and args.get(target.param) == matched[0]
    )
