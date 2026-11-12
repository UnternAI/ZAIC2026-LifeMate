from __future__ import annotations

import re
from dataclasses import fields
from types import SimpleNamespace

import pytest

import modules.datagen.checks.episode.batch as batch
import modules.datagen.checks.episode.calc as calc
import modules.datagen.checks.episode.registry as registry
import modules.datagen.checks.episode.think_lane as think_lane
import modules.datagen.checks.thinking.hint_leak as HL
import modules.datagen.checks.thinking.language as L
from modules.datagen.agents.native import load_prompt
from modules.datagen.agents.native import solver_prompt
from modules.datagen.checks.episode import GateCtx
from modules.datagen.checks.episode import TurnCtx
from modules.datagen.checks.episode.thinking import StepInfo
from modules.datagen.checks.episode.thinking import core_len
from modules.datagen.checks.episode.thinking import core_register
from modules.datagen.checks.episode.thinking import turn_gate
from modules.datagen.checks.episode.turn_support import support_issues
from modules.datagen.checks.episode.turn_support import turn_value_support
from modules.datagen.contracts.episodes.work import ASK_TOOL
from modules.datagen.contracts.episodes.work import RoundCapture
from modules.datagen.contracts.episodes.work import Rollout
from modules.datagen.contracts.episodes.work import Turn
from modules.datagen.runtime.configuration import load_config
from modules.datagen.runtime.rendering.renderer import time_table
from modules.datagen.runtime.storage.episode_store.blobs import HashOnlyBlobs
from modules.datagen.sources.curriculum import calc as calc_api


CFG_VI = load_config()
CFG_EN = load_config(overrides=EN_LAYER)
VI, EN = CFG_VI.gates, CFG_EN.gates
PROMPT_EN = load_prompt("teacher_solver_en")


PLANTS, INBOX = "nhatkytrongcayban", "hopthudanhbachung"


def ctx_for(gates, **extra) -> GateCtx:
    return GateCtx(cfg=gates, blobs=HashOnlyBlobs(), token_count=lambda s: len(s) // 4, **extra)


def turn_ctx(gates, messages: list[dict], **extra) -> TurnCtx:
    cap = RoundCapture(round=0, messages=messages, tools=[], prompt_sha1="f" * 40)
    return TurnCtx(gctx=ctx_for(gates, **extra), capture=cap, tools=TOOLS)


def decision(note: str, call: dict | None = None) -> SimpleNamespace:
    return SimpleNamespace(note=note, call=call)


def step(note: str, call_name: str | None = None, visible: str = "") -> StepInfo:
    return StepInfo(0, note, call_name is None, visible, frozenset(), "", call_name)


def _names(gates) -> list[str]:
    return [g.__name__ for g in gates]


def test_control_solver_prompt_is_byte_identical():
    assert solver_prompt(CFG_VI) == load_prompt("teacher_solver")
    hinted = CFG_VI.model_copy(update={"roles": CFG_VI.roles.model_copy(update={"solver_format_hint": True})})
    assert solver_prompt(hinted) == load_prompt("teacher_solver").rstrip("\n") + "\n\n" + load_prompt("solver_format_hint")


def style(note: str, **extra) -> list[str]:
    hints = extra.pop("hints", None)
    t = turn_ctx(EN, MSGS0)
    if hints is not None:
        t.gctx.solver_hints = hints
    r = think_lane.turn_think_style(t, decision(note, SEARCH))
    return [] if r.status == "pass" else list(r.reason_codes)


def test_think_style_passes_a_natural_note():
    assert style(NOTE_SEARCH) == []
    assert style(NOTE_SEND, hints=(PROMPT_EN,)) == []


MSGS_SEND = MSGS0 + tool_msg(SEARCH, FOUND)


def freetext(note: str, call: dict = SEND) -> tuple[str, tuple[str, ...]]:
    r = think_lane.turn_freetext_written(turn_ctx(EN, MSGS_SEND), decision(note, call))
    return r.status, r.reason_codes


def test_value_support_reads_the_spoken_grammar_when_switched_on():
    assert support_issues(MSGS_REMIND, TOOLS, SPOKEN, REMIND, spoken=True) == []
    assert "temporal_unresolvable" in support_issues(MSGS_REMIND, TOOLS, SPOKEN, REMIND)
    t = TurnCtx(gctx=ctx_for(EN), capture=RoundCapture(0, MSGS_REMIND, [], "f" * 40), tools=TOOLS)
    assert turn_value_support(t, decision(SPOKEN, REMIND)).status == "pass"


def temporal(note: str, call: dict = REMIND) -> tuple[str, tuple[str, ...]]:
    t = TurnCtx(gctx=ctx_for(EN), capture=RoundCapture(0, MSGS_REMIND, [], "f" * 40), tools=TOOLS)
    r = think_lane.turn_temporal_derivation(t, decision(note, call))
    return r.status, r.reason_codes


def test_temporal_derivation_passes_a_spoken_derivation():
    assert temporal(SPOKEN) == ("pass", ("ok",))


def test_english_frame_registers_the_lane_gates():
    for kind in registry.KINDS:
        for beh in registry.BEHAVIOURS:
            names = registry.required_for(kind, beh, gates=EN)
            assert names == registry.required_for(kind, beh) + ("THINK_STYLE",)
    assert _names(registry.turn_gates(EN))[-2:] == ["turn_think_style", "turn_freetext_written"]
    assert registry.soft_turn_gates(EN) == (think_lane.turn_temporal_derivation,)
    with_support = EN.model_copy(update={"turn_value_support": True})
    assert registry.soft_turn_gates(with_support) == (turn_value_support, think_lane.turn_temporal_derivation)
    case = make_case()
    ro = make_rollout([(NOTE_SEARCH, SEARCH, FOUND), (NOTE_SEND, SEND, SENT), (NOTE_STOP, None, None)])
    results = {r.name: r for r in registry.evaluate(case, ro, ctx_for(EN))}
    assert results["THINK_STYLE"].status == "pass"
    assert results["FREETEXT_WRITTEN"].status == "pass"
    assert "TEMPORAL_DERIVATION" not in results and "STOP_GROUNDING" not in results


def test_gate_inputs_pass_the_solver_prompt_only_under_the_english_frame():
    text = solver_prompt(CFG_EN)
    has_field = "solver_hints" in {f.name for f in fields(GateCtx)}
    assert think_lane.gate_inputs(CFG_EN, text) == ({"solver_hints": (text,)} if has_field else {})
    assert think_lane.solver_hints(SimpleNamespace(solver_hints=(text,))) == (text,)
    assert think_lane.solver_hints(SimpleNamespace()) == think_lane.fallback_hints()


def p10(cfg, notes: list[str]):
    return batch.english_p10_gate(batch.BatchView(cfg=cfg, blobs=HashOnlyBlobs(), sessions=stats(notes), train_mix={}))


def test_solver_prompt_selects_the_english_prompt():
    assert solver_prompt(CFG_EN) == PROMPT_EN
    hinted = CFG_EN.model_copy(update={"roles": CFG_EN.roles.model_copy(update={"solver_format_hint": True})})

    assert solver_prompt(hinted) == PROMPT_EN.rstrip("\n") + "\n\n" + load_prompt("solver_format_hint_en")
