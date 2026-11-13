from __future__ import annotations

import json
import re
import unicodedata

MAX_CHARS = 400
MAX_NUMBER_CHARS = 40


ISO_TIME = re.compile(r"\d{4}-\d{2}-\d{2}|\dT\d{2}:\d{2}|\b\d{2}:\d{2}:\d{2}\b|\+\d{2}:\d{2}\b|(?<!\d)-\d{2}:\d{2}\b")

LIST_LINE = re.compile(r"^\d+[.)]\s")

IDENTIFIER = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b")

WORD = re.compile(r"[^\W\d_]+")
NAME_WORD = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*")
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")

CODE = re.compile(r"[A-Za-z0-9]+(?:[-.][A-Za-z0-9]+)*")

UNIT_FORM = re.compile(r"\d+(?:[.,]\d+)*(?:k|km|m|cm|mm|kg|g|kwh|kw|w|h|p|ph|s|gb|mb|l|ml|d|vn|vnd)|\d{1,2}h\d{0,2}", re.IGNORECASE)


UNICODE_ESCAPE = re.compile(r"\\u([0-9a-fA-F]{4})")


def context_text(messages: list[dict]) -> str:

    parts = []
    for message in messages or []:
        content = message.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif content is not None:
            parts.append(json.dumps(content, ensure_ascii=False))
        if message.get("role") != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            function = call.get("function") or call
            if function.get("name"):
                parts.append(str(function["name"]))
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except ValueError:
                    parts.append(arguments)
                    continue
            if arguments is not None:
                parts.append(json.dumps(arguments, ensure_ascii=False))
    return "\n".join(parts)


def readings(token: str) -> set:

    if len(token) > MAX_NUMBER_CHARS:
        return set()
    groups = SEPARATOR.split(token)
    if len(groups) == 1:
        return {int(token)}
    if 1 <= len(groups[0]) <= 3 and all(len(g) == 3 for g in groups[1:]):
        return {int("".join(groups))}
    if len(groups) == 2 and len(groups[1]) != 3:
        head, tail = groups
        return {float(head + "." + tail), int(head), int(tail)}
    return {int(g) for g in groups}


def _unescape(text: str) -> str:

    if "\\u" not in text:
        return text

    def char(m):
        code = int(m.group(1), 16)
        return m.group(0) if 0xD800 <= code <= 0xDFFF else chr(code)

    return UNICODE_ESCAPE.sub(char, text)


def _scaled(options: set, scale) -> set:

    mult = SCALES[scale.group(1).lower()]
    half = mult // 2 if scale.group(2) else 0
    return {r * mult + half for r in options}


def _context_numbers(context: str) -> set:

    values = set()
    for m in NUMBER.finditer(context):
        token = m.group()
        if len(token) > MAX_NUMBER_CHARS:
            continue
        values |= readings(token)
        values |= {int(g) for g in SEPARATOR.split(token)}
        scale = SCALE.match(context, m.end())
        if scale:
            values |= _scaled(readings(token), scale)
    return values


def _seen(value, values: set) -> bool:
    return value in values or any(abs(value - v) < 1e-6 for v in values)


def _has_emoji(text: str) -> bool:
    for ch in text:
        cp = ord(ch)
        if unicodedata.category(ch) == "So" or 0x1F000 <= cp <= 0x1FAFF or 0x2600 <= cp <= 0x27BF:
            return True
    return False


def _has_markup(text: str) -> bool:

    if "**" in text or "`" in text or "<think" in text or "</" in text or "<|" in text or "|>" in text:
        return True
    for line in text.split("\n"):
        line = line.lstrip()
        if line.startswith(LINE_MARKS) or LIST_LINE.match(line):
            return True
    return False


def _names_tool(text: str, tool_names) -> bool:

    low = text.lower()
    for name in tool_names or ():
        if not isinstance(name, str) or not name:
            continue
        name = name.lower()
        forms = {name, name.replace(".", "__")} if "." in name else set()
        forms |= {part for part in name.split(".") if "_" in part}
        if any(form in low for form in forms):
            return True
    return bool(WIRE_NAME.search(text))


def _not_vietnamese(text: str) -> bool:

    words = [w.lower() for w in WORD.findall(text)]
    marked = sum(1 for w in words if any(ch in MARKED for ch in w))
    low = marked < 0.25 * len(words) if len(words) >= 4 else marked == 0
    english_run = any(all(w in ENGLISH for w in words[i:i + 3]) for i in range(len(words) - 2))
    return low or english_run


def _unseen_numbers(text: str, values: set, skip_spans: list) -> list[str]:

    unseen = []
    for m in NUMBER.finditer(text):
        if any(a <= m.start() and m.end() <= b for a, b in skip_spans):
            continue
        token = m.group()
        options = readings(token)
        if not options:
            unseen.append(token[:20] + "...")
            continue
        scale = SCALE.match(text, m.end())
        if scale:

            ok = any(_seen(v, values) for v in _scaled(options, scale))
        else:
            ok = any(_seen(v, values) for v in options) or all(r < 13 for r in options)
        if not ok and token not in unseen:
            unseen.append(token)
    return unseen


def _sentence_start(text: str, pos: int) -> bool:

    prefix = text[:pos].rstrip(BEFORE_SENTENCE)
    return not prefix or prefix[-1] in SENTENCE_END


def _unseen_names(text: str, folded_context: str) -> list[str]:

    runs, run = [], []
    for m in NAME_WORD.finditer(text):
        capital = m.group()[0].isupper()
        if capital and run and text[run[-1].end():m.start()] == " ":
            run.append(m)
            continue
        if len(run) >= 2:
            runs.append(run)
        run = [m] if capital else []
    if len(run) >= 2:
        runs.append(run)
    unseen = []
    for run in runs:
        if _sentence_start(text, run[0].start()):
            run = run[1:]
        if len(run) < 2 or all(m.group().casefold() in CALENDAR_WORDS for m in run):
            continue
        phrase = text[run[0].start():run[-1].end()]
        if " ".join(phrase.casefold().split()) not in folded_context and phrase not in unseen:
            unseen.append(phrase)
    return unseen


def check_reply(reply: str, context: str, tool_names=(), kind: str = "stop") -> tuple[list[str], list[str]]:

    result = explain(reply, context, tool_names, kind)
    return result["reasons"], result["flags"]
