from __future__ import annotations

import hashlib
import itertools
import re
from dataclasses import dataclass
from types import ModuleType
from typing import Literal
from typing import Protocol
from typing import Sequence

from modules.datagen.contracts.native import ArtifactRef
from modules.datagen.contracts.native import GateResult
from modules.datagen.contracts.native import canonical_hash
from modules.datagen.contracts.episodes.work import Utterance

Pattern = Literal["none", "main_right", "alt_right", "both_wrong", "mixed"]
SURVIVAL_GATE = "ASR_SURVIVAL"
FORMAT_GATE = "BLOCK_FORMAT"
_CHECKER = "modules.datagen.sources.asr.base.v1"


@dataclass(frozen=True)
class SpeechRender:


    main: str
    alt_whisper: str
    block: str
    history_blocks: tuple[str, ...]
    diff_spans: int
    pattern: Pattern


class AsrChannel(Protocol):


    name: str

    def render(
        self,
        utt: Utterance,
        history_texts: Sequence[str],
        seed: int,
        *,
        history_audio: Sequence[str] = (),
    ) -> SpeechRender: ...


class AsrCacheMiss(KeyError):
    ...


class AsrChannelError(RuntimeError):
    ...


def speech_modules() -> tuple[ModuleType, ModuleType, ModuleType]:

    from modules.asr.ensemble import equiv, textnorm_frozen, user_speech

    return user_speech, textnorm_frozen, equiv


def to_spoken(text: str) -> str:

    from modules.agent.v75.spoken import to_spoken as render_spoken

    return render_spoken(text)


def parse_block(block: str) -> dict[str, str]:

    us, _, _ = speech_modules()
    out: dict[str, str] = {}
    for line in block.splitlines():
        name, sep, rest = line.partition(": ")
        if sep and name in us.SOURCES:
            out[name] = rest
    if "main" not in out:
        raise ValueError("block has no main line")
    return out


def render_block(hyps: dict[str, str], *, history: bool = False) -> tuple[str, int]:

    us, _, _ = speech_modules()
    built = us.build({k: v for k, v in hyps.items() if v is not None})
    return us.render(built, history=history), len(built["slots"])


def _canon(text: str) -> tuple:
    us, tn, eq = speech_modules()
    return eq.seq_key(tn.norm(text))


def classify(main: str, alt: str, clean: str) -> Pattern:

    c, m = _canon(clean), _canon(main)
    a = _canon(alt) if alt else m
    if m == c and a == c:
        return "none"
    if m == c:
        return "main_right"
    if a == c:
        return "alt_right"
    return "both_wrong" if m == a else "mixed"


def _lattice(r: SpeechRender) -> list[list[tuple[str, ...]]]:

    us, _, _ = speech_modules()
    b = us.build({"main": r.main, "alt_whisper": r.alt_whisper or None})
    main, cols, pos = b["tokens"]["main"], [], 0
    for sl in b["slots"]:
        cols += [[(t,)] for t in main[pos : sl["start"]]]
        cols.append(sorted({tuple(o.split()) for o in sl["options"].values()}))
        pos = sl["end"]
    return cols + [[(t,)] for t in main[pos:]]


def _lattice_contains(cols: list[list[tuple[str, ...]]], v: list[str]) -> bool:

    n = len(v)
    states: set[int] = (
        set()
    )
    for alts in cols:
        new: set[int] = set()
        for a in alts:
            if not a:
                new |= states
                continue
            for p in states | {0}:
                for start in range(len(a)) if p == 0 else (0,):
                    seg = a[start:]
                    take = min(len(seg), n - p)
                    if list(seg[:take]) != v[p : p + take]:
                        continue
                    if p + take == n:
                        return True
                    new.add(p + take)
        states = new
    return False


_MAX_LATTICE_PATHS = 4096


def _iso_date_hit(
    value: str, r: SpeechRender, now_year: int | None
) -> str | None:

    from modules.datagen.checks.episode.textutil import _iso_date_patterns, norm

    patterns = [re.compile(p) for p in _iso_date_patterns(value, now_year)]
    if not patterns:
        return None

    def said(text: str) -> bool:
        t = norm(text)
        return any(p.search(t) for p in patterns)

    if said(r.main):
        return "main"
    if r.alt_whisper and said(r.alt_whisper):
        return "alt_whisper"
    cols = _lattice(r)
    paths = 1
    for c in cols:
        paths *= len(c)
        if paths > _MAX_LATTICE_PATHS:
            return None
    for path in itertools.product(*cols):
        if said(" ".join(" ".join(a) for a in path)):
            return "diff"
    return None


def survives(
    value: object, r: SpeechRender, *, now_year: int | None = None
) -> str | None:

    us, tn, _ = speech_modules()
    readings = []
    for tokens in (tn.norm(str(value)), us.toks(to_spoken(str(value)))):
        keyed = [tn.key(t) for t in tokens]
        if keyed and keyed not in readings:
            readings.append(keyed)
    if not readings:
        return None
    main = [tn.key(t) for t in us.toks(r.main)]
    alt = [tn.key(t) for t in us.toks(r.alt_whisper)] if r.alt_whisper else []
    for where, hyp in (("main", main), ("alt_whisper", alt)):
        for v in readings:
            if any(hyp[i : i + len(v)] == v for i in range(len(hyp) - len(v) + 1)):
                return where
    cols = [[tuple(tn.key(t) for t in a) for a in c] for c in _lattice(r)]
    if any(_lattice_contains(cols, v) for v in readings):
        return "diff"
    return _iso_date_hit(str(value), r, now_year)


def value_survival(
    values: Sequence[str], r: SpeechRender, *, now_year: int | None = None
) -> GateResult:

    vals = [str(v) for v in values]
    base = dict(
        name=SURVIVAL_GATE,
        input_hash=canonical_hash({"values": vals, "block": r.block}),
        checker_hash=canonical_hash(_CHECKER),
        criteria_hash=canonical_hash("each value readable in main|alt|diff"),
    )
    if not vals:
        return GateResult(
            status="unknown", reason_codes=("no_values",), evidence_refs=(), **base
        )
    where = [survives(v, r, now_year=now_year) for v in vals]
    if all(where):
        return GateResult(
            status="pass",
            reason_codes=("all_recoverable",),
            evidence_refs=(_evidence(r),),
            **base,
        )
    return GateResult(
        status="fail",
        reason_codes=("asr_unrecoverable",),
        evidence_refs=(_evidence(r),),
        **base,
    )


HISTORY_HEAD = '<user_speech turn="history">'


def _roundtrips(block: str) -> bool:

    lines = block.split("\n")
    if lines[0] == HISTORY_HEAD:
        return (
            len(lines) == 4
            and lines[1].startswith("main: ")
            and lines[2].startswith("diff: ")
            and lines[3] == "</user_speech>"
        )
    return render_block(parse_block(block))[0] == block


def block_format(r: SpeechRender) -> GateResult:

    base = dict(
        name=FORMAT_GATE,
        input_hash=canonical_hash(r.block),
        checker_hash=canonical_hash(_CHECKER),
        criteria_hash=canonical_hash("parse then render equals block"),
    )
    try:
        ok = _roundtrips(r.block)
    except (ValueError, AssertionError):
        ok = False
    if ok:
        return GateResult(
            status="pass",
            reason_codes=("roundtrip",),
            evidence_refs=(_evidence(r),),
            **base,
        )
    return GateResult(
        status="fail",
        reason_codes=("block_format",),
        evidence_refs=(_evidence(r),),
        **base,
    )
