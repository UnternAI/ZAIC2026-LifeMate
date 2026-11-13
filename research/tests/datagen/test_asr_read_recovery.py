import asyncio
import dataclasses
import json
from types import SimpleNamespace as NS

import pytest

from modules.datagen.checks.episode import GateCtx
from modules.datagen.checks.episode import registry
from modules.datagen.contracts.episodes.work import (
    CaseSpec,
    EnvSpec,
    Gold,
    Lineage,
    PublicSession,
    Rollout,
    Turn,
    Utterance,
)
from modules.datagen.contracts.native import canonical_bytes, canonical_hash
from modules.datagen.pipelines.native.ladder import required_gates
from modules.datagen.runtime.configuration import load_config
from modules.datagen.runtime.episode.adapter import (
    HarnessAgent,
    RenderSpec,
    tool_map_from_catalog,
)
from modules.datagen.runtime.episode.backends import TeacherBackend
from modules.datagen.runtime.storage.episode_store.blobs import BlobStore
from modules.datagen.sources.asr.base import make_render
from modules.datagen.sources.base import (
    AuthorNotes,
    case_asr_gates,
    load_case,
    put_case,
)
from modules.datagen.sources.synthetic.apps import SynthApps

TAG = "asr:read_recovery"
GATE = "ASR_READ_RECOVERY"


def turn(index, call, result, *, valid=True):
    return Turn(
        index,
        "a" * 40,
        None,
        None,
        None,
        None,
        "teacher_native",
        call,
        "",
        {"ok": valid},
        result,
        (),
        "invented",
        None,
        "tool_calls",
    )


def rollout(
    case,
    *,
    results=(RESULT, {"ok": True, "done": True}),
    calls=None,
    final_hash="final",
    terminal="stop",
):
    calls = tuple(calls if calls is not None else case.gold.calls)
    turns = tuple(turn(i, c, r) for i, (c, r) in enumerate(zip(calls, results)))
    return Rollout(
        "attempt",
        case.case_id,
        "asr",
        0,
        0,
        "solver",
        "invented",
        turns,
        (),
        calls,
        final_hash,
        terminal,
    )


def proof(case, blobs, observed):
    return registry.GATES[GATE](case, observed, GateCtx(load_config().gates, blobs))


def test_unique_own_gold_read_permits_only_a_conditional_draw(tmp_path):
    case, blobs = fixture(tmp_path)
    gates = case_asr_gates(case, "asr", blobs)
    assert gates["ASR_SURVIVAL"].status == "pass"
    assert "unique_gold_read_requires_blind_proof" in gates["ASR_SURVIVAL"].reason_codes
    src = object.__new__(SynthApps)
    src.cfg = load_config()
    assert GATE in required_gates(src, case, "asr")
    assert GATE not in required_gates(src, case, "text")
    missing = registry.verdict([gates["ASR_SURVIVAL"]], ["ASR_SURVIVAL", GATE])
    assert missing[0:2] == ("rejected", "unknown")
    assert proof(case, blobs, rollout(case)).status == "pass"
    assert proof(case, blobs, None).status == "unknown"
    assert load_case(blobs, put_case(blobs, case)) == case


def test_changed_gold_or_author_evidence_cannot_certify_a_previous_attempt(tmp_path):
    case, blobs = fixture(tmp_path)
    observed = rollout(case)
    assert (
        proof(
            dataclasses.replace(
                case, gold=dataclasses.replace(case.gold, final_hash="changed")
            ),
            blobs,
            observed,
        ).status
        != "pass"
    )
    notes = blobs.get_json(case.author_sha)
    notes["asr_recovery"]["reads"][0]["call"] = WRITE
    changed = dataclasses.replace(
        case, author_sha=blobs.put(notes, "author_notes").sha256
    )
    assert proof(changed, blobs, observed).status != "pass"


class NoEnv:
    def get_tool_calls(self):
        return []

    def get_state_hash(self):
        return "initial"


class Renderer:
    def render(self, messages, tools):
        return json.dumps({"messages": messages, "tools": tools}, ensure_ascii=False)

    def count_tokens(self, text):
        return len(text)
