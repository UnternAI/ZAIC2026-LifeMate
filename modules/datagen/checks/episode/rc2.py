from __future__ import annotations

import json
import re
from functools import lru_cache

from modules.datagen.contracts.native import canonical_hash

from modules.datagen.checks.episode import make_result
from modules.datagen.checks.teacher import TeacherSelectionReference, grade_teacher_response
from modules.datagen.agents.prompts.router import AOD_ROUTED, routed_variant, route_v75pkg, with_speech, v75pkg_hint


def enabled(cfg) -> bool:
    return getattr(cfg, 'teacher_policy', None) == 'rc2'


def wire_gate(cfg) -> bool:

    return bool(getattr(cfg, 'rc2_wire_gate', None))


WIRE_SPELLING = re.compile(r'[A-Za-z0-9_]*[A-Za-z0-9]__[A-Za-z][A-Za-z0-9_]*')


def wire_name(note) -> str | None:

    match = WIRE_SPELLING.search(note or '')
    return match.group(0) if match else None


def turn_rc2_thinking(ctx, decision):
    verdict = grade(ctx.capture, decision, wire=wire_gate(ctx.gctx.cfg), variant=routed_variant(*ctx.gctx.solver_hints), count_tokens=getattr(ctx.gctx, "token_count", None))
    return make_result(ctx.gctx, 'RC2_THINKING', 'pass' if verdict.passed else 'fail',
                       verdict.reasons, {'verdict': verdict.model_dump(mode='json'),
                                        'input_hash': canonical_hash([ctx.capture.messages, ctx.capture.tools, decision.note, decision.call, decision.student_text])},
                       turn_rc2_thinking, criteria={'checker': checker_hash()})


def turn_rc2_answer(ctx, decision):
    from modules.datagen.runtime.episode.rows import action_text

    missing = decision.call is None and not action_text(decision.student_text)
    return make_result(ctx.gctx, 'RC2_ANSWER', 'fail' if missing else 'pass',
                       ['no_answer_text'] if missing else [],
                       {'round': ctx.capture.round, 'student_text': decision.student_text}, turn_rc2_answer)


def select_masks(case, rollout, *, wire=False, variant='asr_aod2', count_tokens=None):

    from dataclasses import replace

    captures = {c.round: c for c in rollout.captures}
    turns = []
    for turn in rollout.turns:
        if turn.round >= rollout.prefix_rounds and turn.thinking_source == 'teacher_native':
            capture = captures[turn.round]
            result = grade(capture, turn, hidden_words=hidden_words(case, capture, rollout.track), wire=wire, variant=variant, count_tokens=count_tokens)
            turn = replace(turn, mask_thinking=not result.passed)
        turns.append(turn)
    return replace(rollout, turns=tuple(turns))


@lru_cache(maxsize=1)
def checker_hash():
    from modules.datagen.checks.teacher import selection_checker_hash

    return selection_checker_hash({})


def public_prefix(capture):

    messages = [dict(m) for m in capture.messages]
    for message in messages:
        if message.get('role') == 'assistant' and message.get('tool_calls'):
            message['content'] = ''
            message.pop('reasoning_content', None)
            message.pop('reasoning', None)
    return messages
