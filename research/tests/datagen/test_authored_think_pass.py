import asyncio
import json
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import authored_reply_pass as rp
import authored_think_chunks as chunks
import authored_think_pass as tp


def backend(monkeypatch, item: dict, outcomes: list) -> tuple:
    from modules.datagen.runtime.episode import rows

    def render(tok, messages, tools, content, calls, note):
        return (note or "") + "\n</think>\n\n" + content + "<|im_end|>"

    monkeypatch.setattr(rows, "render_target", render)
    back = rp.make_backend(None, "low", 1024, None, None, item, None)
    sent = []
    remaining = iter(outcomes)

    async def send(request):
        sent.append(request)
        got = next(remaining)
        if isinstance(got, Exception):
            raise got
        return got

    back._send = send
    return back, sent


def solve(monkeypatch, outcomes, *, item=None, grader=None, draws=6):
    item = items()[0] if item is None else item
    back, sent = backend(monkeypatch, item, outcomes)
    grader = grader or (lambda capture, decision: NS(passed=True, reasons=[]))
    rec = asyncio.run(tp.solve_item(item, back, grader, draws, {}))
    return rec, sent


def test_kept_on_first_draw_with_reasoning_byte_for_byte(monkeypatch):
    rec, sent = solve(monkeypatch, [response(CALL)])
    assert len(sent) == rec["draws_used"] == rec["requests_sent"] == 1
    assert rec["kept"] is True and rec["thinking"].encode() == THOUGHT.encode()
    assert rec["reply"] is None and rec["refusals"] == []
    assert rec["usage"] == {"prompt_tokens": 120, "completion_tokens": 30}
    assert set(rp.FIELDS) <= rec.keys()
    assert json.loads(json.dumps(rec))["thinking"] == THOUGHT


def test_two_calls_refused_even_if_the_first_is_gold(monkeypatch):
    rec, _ = solve(monkeypatch, [response(CALL, CALL), response(CALL)])
    assert rec["kept"] and "multi_call" in rec["refusals"][0]["reasons"]
    assert "tool_call_count:2" in rec["refusals"][0]["reasons"]


def test_bad_arguments_are_not_accepted_as_an_empty_object(monkeypatch):
    empty = {**CALL, "arguments": {}}
    rec, _ = solve(monkeypatch, [response(empty, bad_arguments=(0,))], item={**items()[0], "gold": empty}, draws=1)
    assert not rec["kept"] and rec["refusals"][0]["reasons"] == ["bad_arguments"]


def test_checker_reasons_are_recorded_and_next_draw_is_kept(monkeypatch):
    seen = []

    def grade(capture, decision):
        seen.append((capture, decision))
        return NS(passed=len(seen) == 2, reasons=["language_talk", "value_unquoted"] if len(seen) == 1 else [])

    rec, _ = solve(monkeypatch, [response(CALL), response(CALL)], grader=grade)
    assert rec["kept"] and rec["refusals"] == [{"draw": 1, "reasons": ["language_talk", "value_unquoted"]}]
    assert seen[0][1].note == THOUGHT and seen[0][1].call == CALL


def test_real_native_checker_is_called_with_the_capture_and_equal_action(monkeypatch):
    from modules.datagen.checks.episode import rc2

    seen = []

    def grade(capture, decision):
        seen.append(decision.call)
        return NS(passed=True, reasons=[])

    monkeypatch.setattr(rc2, "grade", grade)
    rec, _ = solve(monkeypatch, [response(CALL)], grader=rc2.grade)
    assert rec["kept"] and seen == [CALL]


def test_terminal_call_and_empty_content_are_refused(monkeypatch):
    rec, _ = solve(monkeypatch, [response(CALL), response(content="   "), response()], item=items()[1])
    assert rec["kept"] and rec["draws_used"] == 3
    assert "tool_call_count:1" in rec["refusals"][0]["reasons"]
    assert "empty" in rec["refusals"][1]["reasons"]


def test_all_draws_refused_masks_the_item(monkeypatch):
    rec, sent = solve(monkeypatch, [response({**CALL, "arguments": {}})] * 3, draws=3)
    assert not rec["kept"] and rec["thinking"] is None and rec["reply"] is None and len(sent) == 3
    assert len(rec["refusals"]) == 3 and rec["disposition"][0] == "rejected"


def test_uncertain_delivery_is_not_retried(monkeypatch):
    from modules.datagen.runtime.providers.base import ProviderError

    rec, sent = solve(monkeypatch, [ProviderError("uncertain", "timeout"), response(CALL)])
    assert not rec["kept"] and len(sent) == 1 and rec["status"] == "error"
    assert rec["requests_unknown"] == 1
