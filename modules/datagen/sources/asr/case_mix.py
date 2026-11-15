from __future__ import annotations

import itertools
import re
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any
from typing import Mapping
from typing import Sequence

import numpy as np

KINDS = ("complementary", "shared")
ROLES = ("final", "history")
REALISED = (*TYPES, "both")
MIX_STREAM = 0xCA5E
TRY_STREAM = 0x7E1
DIGIT_STREAM = 0xD161
MAX_KIND_SLOTS = 12
TAG = "asr_case:"
RECORD_CACHE = 512


RELEASE_AFTER = 4


WHISPER_DIGITS = {"multi": 0.40, "single": 0.11}


def _key(tokens: Sequence[str]) -> str:
    from modules.asr import equiv

    return "".join(equiv.seq_key(list(tokens)))


def turn_type(main: str, alt: str, clean: str) -> tuple[str, str | None]:

    from modules.asr import textnorm
    from modules.asr import user_speech

    block = user_speech.build({"main": main, "alt_whisper": alt})
    if user_speech.is_agreed(block):
        return "agree", None
    clean_tokens = textnorm.norm(clean)
    want = _key(clean_tokens)
    g = _key(block["tokens"]["main"]) == want
    w = _key(block["tokens"]["alt_whisper"]) == want
    if g and w:
        return "both", None
    if g:
        return "gip_right", None
    if w:
        return "whisper_right", None
    return "neither", neither_kind(block, clean_tokens)


def assign(mix: CaseMix, role: str, mix_seed: int, turn: int) -> tuple[str | None, str | None]:

    targets = mix.targets(role)
    if targets is None:
        return None, None
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence((int(mix_seed), MIX_STREAM, int(turn)))))
    u, v = rng.random(), rng.random()
    acc, want = 0.0, TYPES[-1]
    for t in TYPES:
        acc += float(targets[t])
        if u < acc:
            want = t
            break
    shared = mix.shared(role)
    kind = None if want != "neither" or shared is None else ("shared" if v < shared else "complementary")
    return want, kind


@dataclass(frozen=True)
class TurnRecord:
    turn: str
    assigned: str | None
    assigned_kind: str | None
    realised: str
    kind: str | None
    tries: int
    fallback: bool
    released: bool = False

    def as_dict(self) -> dict:
        return {
            "turn": self.turn,
            "assigned": self.assigned,
            "assigned_kind": self.assigned_kind,
            "realised": self.realised,
            "kind": self.kind,
            "tries": self.tries,
            "fallback": self.fallback,
            "released": self.released,
        }


def draw_turn(
    mix: CaseMix,
    hyps_of: Any,
    text: str,
    seed: int,
    turn: int,
    scale: float,
    role: str,
    mix_seed: int,
    *,
    release: bool = False,
) -> tuple[dict[str, str], str, TurnRecord]:

    want, want_kind = assign(mix, role, mix_seed, turn)
    seen: dict[tuple[str, str | None], tuple[dict, str, tuple, int]] = {}
    free = want is None or release
    tries = 1 if free else int(mix.max_tries)
    chosen = None
    for i in range(tries):
        key = (int(seed), int(turn)) if i == 0 else (int(seed), int(turn), TRY_STREAM, i)
        hyps, clean = hyps_of(text, key, scale)
        got = turn_type(hyps["main"], hyps["alt_whisper"], clean)
        seen.setdefault(got, (hyps, clean, key, i + 1))
        if free or (got[0] == want and (want_kind is None or got[1] == want_kind)):
            chosen, fallback = (got, hyps, clean, key, i + 1), False
            break
    if chosen is None:
        order = NEAREST[(want, want_kind)]
        got = next((g for g in order if g in seen), next(iter(seen)))
        hyps, clean, key, _ = seen[got]
        chosen, fallback = (got, hyps, clean, key, tries), True
    (realised, kind), hyps, clean, key, n = chosen
    if mix.whisper_digits:
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence((*key, DIGIT_STREAM))))
        hyps = {**hyps, "alt_whisper": whisper_digit_form(hyps["alt_whisper"], mix.whisper_digits, rng)}
    name = "final" if role == "final" else f"h{int(turn) - 1}"
    return hyps, clean, TurnRecord(name, want, want_kind, realised, kind, n, fallback, bool(release and want is not None))


class RecordCache:


    def __init__(self, size: int = RECORD_CACHE):
        self.size, self.items = size, OrderedDict()

    def put(self, key: tuple, records: tuple[TurnRecord, ...]) -> None:
        self.items[key] = records
        self.items.move_to_end(key)
        while len(self.items) > self.size:
            self.items.popitem(last=False)

    def get(self, key: tuple) -> tuple[TurnRecord, ...] | None:
        return self.items.get(key)


def record_tags(records: Sequence[TurnRecord]) -> frozenset[str]:

    def s(x: object) -> str:
        return "-" if x is None else str(x)

    return frozenset(
        f"{TAG}{r.turn}:{s(r.assigned)}:{s(r.assigned_kind)}:{r.realised}:{s(r.kind)}:{r.tries}:{int(r.fallback)}"
        f":{int(r.released)}"
        for r in records
    )


def records_from_tags(tags: Sequence[str] | frozenset[str]) -> list[dict] | None:

    out = []
    for tag in tags:
        if not tag.startswith(TAG):
            continue
        turn, assigned, akind, realised, kind, tries, fallback, released = tag[len(TAG) :].split(":")
        out.append(
            TurnRecord(
                turn,
                None if assigned == "-" else assigned,
                None if akind == "-" else akind,
                realised,
                None if kind == "-" else kind,
                int(tries),
                fallback == "1",
                released == "1",
            ).as_dict()
        )
    if not out:
        return None
    return sorted(out, key=lambda r: (-1 if r["turn"] == "final" else int(r["turn"][1:])))


_CHUNK = re.compile(r"^(\W*)(.*?)(\W*)$", re.S)


def words_to_digits(words: Sequence[str]) -> str | None:

    ws = list(words)
    if len(ws) >= 3 and all(w in DIGIT for w in ws):
        return "".join(str(DIGIT[w]) for w in ws)
    total, part, last = 0, [], None
    for w in ws:
        if w in SCALE:
            value = _below_thousand(part)
            if value is None or (last is not None and SCALE[w] >= last):
                return None
            total, part, last = total + value * SCALE[w], [], SCALE[w]
        else:
            part.append(w)
    if part:
        value = _below_thousand(part)
        if value is None:
            return None
        total += value
    if total >= 10_000:
        return f"{total:,}".replace(",", ".")
    return str(total)


def _core(chunk: str) -> tuple[str, str, str]:
    return _CHUNK.match(chunk).groups()


def number_spans(chunks: Sequence[str]) -> list[tuple[int, int, str]]:

    from modules.asr import textnorm

    cores = [_core(c) for c in chunks]
    words = [core.lower() for _, core, _ in cores]
    out, i = [], 0
    while i < len(chunks):
        if words[i] not in NUMBER:
            i += 1
            continue
        j = i
        while j < len(chunks) and words[j] in NUMBER and (j == i or not cores[j][0]) and (j == i or not cores[j - 1][2]):
            j += 1
        run = (i, j)
        k = i
        while k < j:
            found = None
            for end in range(j, k, -1):
                span = words[k:end]
                if len(span) == 1 and not (
                    run == (k, end)
                    and span[0] in SINGLE
                    and ((end < len(words) and words[end] in AFTER) or (k > 0 and words[k - 1] in BEFORE))
                ):
                    continue
                digits = words_to_digits(span)
                if digits is not None and textnorm.norm(digits) == textnorm.norm(" ".join(span)):
                    found = (k, end, digits)
                    break
            if found is None:
                k += 1
                continue
            out.append(found)
            k = found[1]
        i = j
    return out


def whisper_digit_form(line: str, rates: Mapping[str, float], rng: np.random.Generator) -> str:

    chunks = line.split()
    spans = number_spans(chunks)
    if not spans:
        return line
    out, pos = [], 0
    for start, end, digits in spans:
        if rng.random() >= float(rates["single" if end - start == 1 else "multi"]):
            continue
        out += chunks[pos:start]
        lead, trail = _core(chunks[start])[0], _core(chunks[end - 1])[2]
        out.append(f"{lead}{digits}{trail}")
        pos = end
    return " ".join(out + chunks[pos:])
