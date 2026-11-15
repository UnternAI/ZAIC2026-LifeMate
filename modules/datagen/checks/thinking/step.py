from __future__ import annotations

import re
from dataclasses import dataclass

import modules.datagen.checks.thinking.fidelity as F
import modules.datagen.checks.thinking.grounding as G
import modules.datagen.checks.thinking.hint_leak as HL
import modules.datagen.checks.thinking.language as L
import modules.datagen.checks.thinking.meta as M
import modules.datagen.checks.thinking.temporal as T


IDLIKE_RE = re.compile(
    r"\b(?=[A-Za-z0-9_\-]*[A-Za-z])(?=[A-Za-z0-9_\-]*\d)[A-Za-z][A-Za-z0-9]*(?:[_\-][A-Za-z0-9]+)+\b"
    r"|\b[a-z]+\d+[a-z0-9]*\b"
)
MAX_THINKING_TOKENS = 1024
CHARS_PER_TOKEN = 3.5


def _talk(rx: re.Pattern, reasoning: str, visible: str) -> bool:

    low = (visible or "").lower()
    return any(m.group(0).lower() not in low for m in rx.finditer(reasoning or ""))


@dataclass(frozen=True)
class StepSelection:
    passed: bool
    reasons: tuple[str, ...]
    tier: (
        str | None
    )
    sft_arguments: dict | None
    parallel: int = 0


def leak_words(reference_text: str, visible: str) -> list[str]:

    seen = {w.lower() for w in WORD_RE.findall(visible or "")}
    return sorted({w.lower() for w in WORD_RE.findall(reference_text or "")} - seen)


def select_step(
    *,
    kind: str,
    gold: dict | None,
    later_gold: list[dict] | None,
    specs: dict[str, dict],
    visible: str,
    reasoning: str,
    calls: list[dict],
    user_text: str = "",
    count_tokens=None,
    max_tokens: int = MAX_THINKING_TOKENS,
    hidden_words: list[str] | None = None,
    require_vietnamese: bool = True,
    last_user: str | None = None,
    results_after_user: list[str] | None = None,
    language_policy: str | None = None,
    hints: tuple[str, ...] | None = None,
) -> StepSelection:

    if language_policy is not None:
        if language_policy not in ("vietnamese", "natural", "english"):
            raise ValueError(f"unknown language policy: {language_policy}")
        require_vietnamese = language_policy == "vietnamese"
    english = language_policy == "english"
    reasoning = (reasoning or "").strip()
    reasons: list[str] = []
    if not reasoning:
        reasons.append("no_reasoning")
    if CJK_RE.search(reasoning):
        reasons.append("cjk")
    if M.check_meta(reasoning, user_text).status.value == "fail":
        reasons.append("meta_leak")
    if HL.check_hint_leak(reasoning, visible, hints=hints).status.value == "fail":
        reasons.append("hint_leak")
    if _talk(INSTRUCTION_TALK_RE, reasoning, visible):
        reasons.append("instruction_talk")
    if _talk(RULE_CITATION_RE, reasoning, visible):
        reasons.append("rule_citation")
    if require_vietnamese and L.check_language(reasoning).status.value == "fail":
        reasons.append("not_vietnamese")
    elif require_vietnamese and L.english_sentences(reasoning):
        reasons.append("english_sentence")
    if english and not L.is_english(reasoning):
        reasons.append("not_english")
    if english and L.language_talk(reasoning, visible, last_user=last_user):
        reasons.append("language_talk")
    if english and len(reasoning) > L.ENGLISH_MAX_CHARS_BY_KIND.get(kind, L.ENGLISH_MAX_CHARS):
        reasons.append("too_long_v75")
    n_tokens = (
        count_tokens(reasoning) if count_tokens else len(reasoning) / CHARS_PER_TOKEN
    )
    if n_tokens > max_tokens:
        reasons.append("too_long")
    if any(tok not in visible for tok in IDLIKE_RE.findall(reasoning)):
        reasons.append("unseen_ids")
    if hidden_words:
        used = {w.lower() for w in WORD_RE.findall(reasoning)}
        if used & set(hidden_words):
            reasons.append("asr_leak")
    tier, sft_arguments, parallel = None, None, 0
    if kind in ("call", "ask") and len(calls) > 1:


        reasons.append("selection:multi_call")
    elif kind in ("call", "ask"):
        spec = specs.get(gold["name"], {})
        sel = F.select_teacher_response(
            spec,
            gold,
            reasoning,
            calls,
            later_gold=later_gold,
            spec_of=specs.get,
            require_fidelity=kind == "call" and is_write_tool(spec),
        )
        if sel.tier is None:


            not_written = "not written out" in sel.reason or sel.reason.startswith(
                "optional "
            )
            reasons.append(
                "selection:"
                + (
                    "multi_call"
                    if len(calls) > 1
                    else "no_call"
                    if not calls
                    else "not_written"
                    if not_written
                    else "mismatch"
                )
            )
        tier, sft_arguments, parallel = sel.tier, sel.sft_arguments, sel.parallel

        if (
            english
            and sel.tier is not None
            and kind == "call"
            and is_write_tool(spec)
            and F.unquoted_free_text(spec, reasoning, sft_arguments or {})
        ):
            reasons.append("freetext_unquoted")
    elif kind in ("stop", "no_call"):
        if calls:
            reasons.append("selection:called_tool")
        else:
            tier = "no_call"


        if (
            results_after_user
            and G.check_grounding(
                reasoning, last_user or "", results_after_user
            ).status.value
            == "fail"
        ):
            reasons.append("stale_thinking")
    else:
        raise ValueError(f"unknown step kind: {kind}")
    if calls:
        t = T.check_teacher_response(visible, reasoning, calls)
        if t.applicable and t.status.value != "pass":
            reasons.append("temporal_fail")
            if IR_TALK_RE.search(reasoning):
                reasons.append(
                    "ir_notation_talk"
                )
    return StepSelection(not reasons, tuple(reasons), tier, sft_arguments, parallel)
