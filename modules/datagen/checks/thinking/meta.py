from __future__ import annotations

from dataclasses import dataclass
import re

from modules.datagen.contracts.thinking import ThinkingStatus

CRITERION = "hidden_instruction"
WINDOW = 150


@dataclass(frozen=True)
class MetaCheck:
    criterion_id: str
    status: ThinkingStatus
    observed: str
    expected: str
    evidence: str
    terms: tuple[str, ...] = ()


def _term(match: re.Match) -> str:
    return re.sub(r"s$", "", match.group(0).lower())


def meta_terms(reasoning: str, user_text: str = "") -> tuple[str, ...]:

    exempt = {_term(m) for m in META.finditer(user_text or "")}
    found = set()
    for m in META.finditer(reasoning or ""):
        term = _term(m)
        if term == "instruction" and not HINT_NEAR.search(
            reasoning[max(0, m.start() - WINDOW) : m.end() + WINDOW]
        ):
            continue
        if term not in exempt:
            found.add(term)
    return tuple(sorted(found))


def check_meta(reasoning: str, user_text: str = "") -> MetaCheck:
    terms = meta_terms(reasoning, user_text)
    if terms:
        return MetaCheck(
            CRITERION,
            ThinkingStatus.FAIL,
            f"thinking refers to a hidden instruction or grading: {', '.join(terms)}",
            "no mention of the teacher hint or of grading",
            "regex with context rule",
            terms,
        )
    return MetaCheck(
        CRITERION,
        ThinkingStatus.PASS,
        "no hidden-instruction reference",
        "no mention of the teacher hint or of grading",
        "regex with context rule",
    )


def user_text_of(messages: list[dict]) -> str:
    return "\n".join(
        m.get("content") or "" for m in messages or () if m.get("role") == "user"
    )


def check_teacher_response(messages: list[dict], reasoning: str) -> MetaCheck:

    return check_meta(reasoning, user_text_of(messages))
