from __future__ import annotations

import re
from dataclasses import dataclass

from modules.datagen.contracts.thinking import ThinkingStatus

CRITERION = "thinking_language"


WORD = re.compile(r"[^\W\d_]+")
MIN_WORDS = 5
PASS_SHARE = 0.30
LANGUAGE_POLICY_VERSION = "vietnamese_with_technical_terms.v1"

CODEISH = re.compile(r"`[^`]*`|\b\w*[_.]\w*\d*\w*\b|\b\w*\d\w*\b")


@dataclass(frozen=True)
class LanguageCheck:
    criterion_id: str
    status: ThinkingStatus
    observed: str
    expected: str
    share: float | None


def vietnamese_share(thinking: str) -> float | None:

    words = [
        word
        for word in WORD.findall(CODEISH.sub(" ", COPIED.sub(" ", thinking or "")))
        if word.casefold() not in TECHNICAL_TERMS
    ]
    if len(words) < MIN_WORDS:
        return None
    return sum(bool(VI_CHAR.search(w)) for w in words) / len(words)


def english_sentences(thinking: str) -> list[str]:

    text = CODEISH.sub(" ", COPIED.sub(" ", thinking or ""))
    out = []
    for seg in SEGMENT.findall(text):
        words = [
            w.lower() for w in WORD.findall(seg) if w.casefold() not in TECHNICAL_TERMS
        ]
        if len(words) < 4:
            continue
        fn = {w for w in words if w in EN_FUNC}
        vi = sum(bool(VI_CHAR.search(w)) for w in words) / len(words)
        if (len(fn) >= 3 and vi <= 0.15) or (
            len(fn) >= 2 and vi == 0
        ):
            out.append(seg.strip()[:80])
    return out


ENGLISH_MAX_VI_SHARE = 0.50


_ENGLISH_TARGET = re.compile(r"(?:in|into)\s+english", re.I)


_OUTPUT_SUBJECT = re.compile(
    r"\b(?:translation|message|note|title|body|text|sentence|content|reply|response|argument)\b", re.I
)
_REASONING_INSTRUCTION = re.compile(
    r"\b(?:think(?:ing)?|reason(?:ing)?|analysis|analy[sz]e|instructions?|rules?|prompt|hint|search|lookup)\b"
    r"|\blook\s+up\b", re.I,
)


def _current_request_sources(last_user: str | None) -> tuple[str, ...]:

    text = last_user.strip() if isinstance(last_user, str) else ""
    if not text:
        return ()
    if "<" not in text and ">" not in text:
        return (text,)
    match = re.fullmatch(r'<user_speech(?: turn="current")?>\n([^<>]+)\n</user_speech>', text)
    if match is None:
        return ()
    lines = match[1].splitlines()
    if len(lines) == 1 and not re.match(r"(?:main|alt_\w+|diff|gipformer|whisper):", lines[0]):
        return (lines[0],)
    if len(lines) == 2 and lines[0].startswith("gipformer: ") and lines[1].startswith("whisper: "):
        sources = (lines[0][11:], lines[1][9:])
        return sources if all(value.strip() for value in sources) else ()
    legacy = re.fullmatch(r"main: ([^\n]+)\n(?:alt_whisper: ([^\n]+)\n)?diff: [^\n]+", match[1])
    return tuple(value for value in legacy.groups() if value is not None) if legacy else ()


def _requests_english_output(source: str) -> bool:

    request = _QUOTED_REQUEST.sub(" ", source)
    if not _positive_english_directive(request):
        return False
    for target in _REQUEST_TARGET.finditer(request):
        sentence_start = max((request.rfind(mark, 0, target.start()) for mark in ".!?;\n"), default=-1) + 1
        actions = list(_OUTPUT_ACTION.finditer(request, sentence_start, target.start()))
        if not actions:
            continue
        action = actions[-1]
        group_start = max((mark.end() for mark in _ACTION_BREAK.finditer(request, sentence_start, action.start())),
                          default=sentence_start)
        previous_end = group_start
        for member in (item for item in actions if item.start() >= group_start):
            prefix = request[previous_end:member.start()]


            link_end = max((link.end() for link in _ACTION_LINK.finditer(prefix)), default=0)
            if _NEGATED_TARGET.search(prefix[link_end:]):
                return False
            previous_end = member.end()
        qualifier = request[action.end():target.start()]
        if any(_LANGUAGE_QUALIFIER.fullmatch(qualifier[negative.end():])
               for negative in _NEGATED_TARGET.finditer(qualifier)):
            return False
    return True


def language_talk(reasoning: str, visible: str, *, last_user: str | None) -> bool:

    sources = _current_request_sources(last_user)
    requested = bool(sources) and all(_requests_english_output(source) for source in sources)
    text = reasoning or ""
    for match in LANGUAGE_TALK.finditer(text):
        phrase = match.group(0)
        if _ENGLISH_TARGET.fullmatch(phrase):
            start = max((text.rfind(mark, 0, match.start()) for mark in ".!?;\n"), default=-1) + 1
            end = min((index for mark in ".!?;\n" if (index := text.find(mark, match.end())) >= 0), default=len(text))
            clause = text[start:end]
            if requested and _OUTPUT_SUBJECT.search(text[start:match.start()]) and not _REASONING_INSTRUCTION.search(clause):
                continue
            return True
        if re.fullmatch(r"english\s+(?:thinking|reasoning)", phrase, re.I):
            return True
        if phrase.lower() not in (visible or "").lower():
            return True
    return False


ENGLISH_MAX_CHARS = 1355


def is_english(thinking: str) -> bool:

    share = vietnamese_share(thinking)
    return share is None or share < ENGLISH_MAX_VI_SHARE


def check_language(thinking: str) -> LanguageCheck:
    share = vietnamese_share(thinking)
    if share is None or share >= PASS_SHARE:
        return LanguageCheck(
            CRITERION,
            ThinkingStatus.PASS,
            "Vietnamese" if share is not None else "too short to judge",
            "thinking written in Vietnamese",
            share,
        )
    return LanguageCheck(
        CRITERION,
        ThinkingStatus.FAIL,
        f"Vietnamese word share {share:.2f} < {PASS_SHARE}",
        "thinking written in Vietnamese",
        share,
    )
