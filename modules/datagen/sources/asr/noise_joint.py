from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from collections import defaultdict
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import Iterable
from typing import Sequence

import numpy as np

from modules.datagen.contracts.native import canonical_hash
from modules.datagen.sources.asr.base import speech_modules
from modules.datagen.sources.asr.noise_fit import spoken_tokens

KIND = "joint"
LINES = ("main", "alt")
ALPHA = 4.0
MAX_ERROR = 0.95
TOP_FORMS = 8


RHYME = re.compile(rf"^[{VOWELS}]{{1,3}}(ch|ng|nh|c|m|n|p|t)?$")


def split_syllable(word: str) -> tuple[str, str, str] | None:

    d = unicodedata.normalize("NFD", word)
    tones = [c for c in d if c in TONE_MARKS]
    if len(tones) > 1:
        return None
    base = unicodedata.normalize("NFC", "".join(c for c in d if c not in TONE_MARKS))
    for onset in (*ONSETS, ""):
        if base.startswith(onset) and RHYME.match(base[len(onset) :]):
            return onset, base[len(onset) :], tones[0] if tones else ""
    return None


def _tone_position(rhyme: str) -> int:
    nucleus = [i for i, c in enumerate(rhyme) if c in VOWELS]
    marked = [i for i in nucleus if rhyme[i] in MARKED]
    if marked:
        return marked[-1]
    if len(nucleus) == 1 or nucleus[-1] != len(rhyme) - 1:
        return nucleus[-1]
    if len(nucleus) == 3:
        return nucleus[1]
    return nucleus[1] if rhyme[nucleus[0]] + rhyme[nucleus[1]] in ("oa", "oe", "uy") else nucleus[0]


def join_syllable(onset: str, rhyme: str, tone: str) -> str:
    if not tone:
        return onset + rhyme
    i = _tone_position(rhyme)
    return unicodedata.normalize("NFC", onset + rhyme[:i] + unicodedata.normalize("NFD", rhyme[i]) + tone + rhyme[i + 1 :])


def shape(word: str) -> str:

    if word in NUMBER_WORDS:
        return "num"
    return "vi" if split_syllable(word) else "for"


def rarity(count: int) -> str:
    for top, name in RARITY:
        if count <= top:
            return name
    return "10+"


def word_class(word: str, count: int) -> str:

    s = shape(word)
    return s if s == "num" else f"{s}:{rarity(count)}"


@dataclass(frozen=True)
class JointNoiseModel:


    words: dict[str, dict]
    classes: dict[str, dict]
    ins: dict[str, dict]
    syll: dict[str, dict]
    meta: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        return {"kind": KIND, "words": self.words, "classes": self.classes, "ins": self.ins, "syll": self.syll, "meta": self.meta}

    @classmethod
    def from_json(cls, doc: dict) -> JointNoiseModel:
        if doc.get("kind") != KIND:
            raise ValueError("not a joint noise model")
        return cls(doc["words"], doc["classes"], doc["ins"], doc["syll"], doc.get("meta", {}))

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_json(), ensure_ascii=False, sort_keys=True, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> JointNoiseModel:
        return cls.from_json(json.loads(Path(path).read_text(encoding="utf-8")))

    def digest(self) -> str:
        return canonical_hash(self.to_json())


    def outcome(self, word: str, scale: float = 1.0) -> tuple[list[float], float]:

        own, cls = self.words.get(word) or {}, self._class(word)
        n, cn = float(own.get("n", 0)), float(cls["n"])
        c = own.get("c") or [0, 0, 0, 0]
        p = [(c[i] + ALPHA * cls["c"][i] / cn) / (n + ALPHA) for i in range(4)]


        errors = [p[1] * scale, p[2] * scale * float(self.meta.get("alt_only", 1.0)), p[3] * scale * float(self.meta.get("both_boost", 1.0))]
        total = sum(errors)
        if total > MAX_ERROR:
            errors = [x * MAX_ERROR / total for x in errors]
        both, cboth = float(c[3]), float(cls["c"][3])
        same = (own.get("same", 0) + ALPHA * (cls.get("same", 0) / cboth if cboth else 0.0)) / (both + ALPHA)
        return [1.0 - sum(errors), *errors], same


    def form(self, word: str, line: str, rng: np.random.Generator) -> str:

        seen = (self.words.get(word) or {}).get(line) or {}
        if seen:
            return _weighted(seen, rng)
        if rng.random() < self._class(word).get("drop", {}).get(line, 0.0):
            return ""
        return self._neighbour(word, rng)


    def sample(self, tokens: Sequence[str], seed: int | Sequence[int], scale: float = 1.0) -> tuple[list[str], list[str]]:

        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed)))


        burst = float(self.meta.get("burst", 0) or 0)
        if scale > 0 and burst > 0:
            scale *= float(rng.gamma(burst, 1.0 / burst))


        drop_keep = float(self.meta.get("drop_keep", 1.0))
        ins_scale = float(self.meta.get("ins_scale", 1.0))
        main, alt = [], []
        wrong_before = {"main": False, "alt": False}

        def written(word: str, line: str) -> str:
            f = self.form(word, line, rng)
            if f == "" and not wrong_before[line] and rng.random() >= drop_keep:
                f = self._neighbour(word, rng)
            return f


        stick = float(self.meta.get("stick", 0) or 0)
        k = 0
        for word in tokens:
            p, same = self.outcome(word, scale)
            if not (k and scale > 0 and rng.random() < stick):
                u = rng.random()
                k = 0 if u < p[0] else 1 if u < p[0] + p[1] else 2 if u < p[0] + p[1] + p[2] else 3
            m = written(word, "main") if k in (1, 3) else word
            if k == 3 and rng.random() < same:
                a = m
            else:
                a = written(word, "alt") if k in (2, 3) else word
            wrong_before["main"], wrong_before["alt"] = m != word, a != word
            if scale > 0:
                for line in LINES:
                    spec = self.ins[line]
                    if spec["to"] and rng.random() < spec["p"] * scale * ins_scale:
                        extra = _weighted(spec["to"], rng)
                        if line == "main":
                            m = f"{m} {extra}".strip()
                        else:
                            a = f"{a} {extra}".strip()
            main.append(m)
            alt.append(a)
        return main, alt


def _weighted(options: dict[str, int], rng: np.random.Generator) -> str | None:
    if not options:
        return None
    keys = sorted(options)
    x, acc = rng.random() * sum(options.values()), 0.0
    for key in keys:
        acc += options[key]
        if x < acc:
            return key
    return keys[-1]


def _garble(word: str, rng: np.random.Generator, *, safe_short: bool = False) -> str:

    if len(word) < 3:
        if safe_short:
            idx = [i for i, c in enumerate(word) if NEAR.get(c)]
            if idx:
                i = idx[int(rng.integers(len(idx)))]
                alts = NEAR[word[i]]
                return word[:i] + alts[int(rng.integers(len(alts)))] + word[i + 1:]
            return word[:-1]
        return word + word[-1]
    for _ in range(6):
        op = int(rng.integers(3))
        if op == 0:
            idx = [i for i, c in enumerate(word) if NEAR.get(c)]
            if idx:
                i = idx[int(rng.integers(len(idx)))]
                alts = NEAR[word[i]]
                new = word[:i] + alts[int(rng.integers(len(alts)))] + word[i + 1 :]
            else:
                new = word
        elif op == 1:
            new = word[: -1 if len(word) < 6 else -2]
        else:
            cut = int(rng.integers(2, max(3, len(word) - 1)))
            new = f"{word[:cut]} {word[cut:-1]}".strip()
        if new != word:
            return new
    return word[:-1]


def _forms(ref: list[str], hyp: list[str]) -> list[str]:

    _, tn, _ = speech_modules()
    out: list[list[str]] = [[] for _ in ref]
    lead: list[str] = []
    i = -1
    for _op, r, h in tn.align(ref, hyp):
        if r:
            i += 1
            if h:
                out[i].append(h)
        elif h:
            (out[i] if i >= 0 else lead).append(h)
    if lead and out:
        out[0] = lead + out[0]
    return [" ".join(x) for x in out]


DIGIT_KEEP = 0.7
_CHUNK = re.compile(r"^(\W*)(.*?)(\W*)$", re.S)
_SEGMENT = re.compile(r"s\d+=\[(.*?)\s\|\s(.*?)\]")


def written_line(text: str, clean: Sequence[str], forms: Sequence[str], rng: np.random.Generator) -> str | None:

    from modules.datagen.sources.asr.base import to_spoken

    out: list[str] = []
    i, carry = 0, ""
    for chunk in text.split():
        lead, core, trail = _CHUNK.match(chunk).groups()
        spoken = to_spoken(core).split() if core else []
        if list(clean[i : i + len(spoken)]) != spoken:
            return None
        got = list(forms[i : i + len(spoken)])
        i += len(spoken)
        if got == spoken:
            keep = not any(c.isdigit() for c in core) or rng.random() < DIGIT_KEEP
            out.append(carry + (chunk if keep else lead + " ".join(spoken) + trail))
            carry = ""
            continue
        words = [w for f in got for w in f.split()]
        if not words:
            if trail and out and out[-1][-1:].isalnum():
                out[-1] += trail
            carry += lead
            continue
        body = " ".join(words)
        if core[:1].isupper():
            body = body[:1].upper() + body[1:]
        out.append(carry + lead + body + trail)
        carry = ""
    if i != len(clean) or not out:
        return None
    line = " ".join(out)
    return line[:1].upper() + line[1:]


def simulate(model: JointNoiseModel, texts: Sequence[str], scale: float | None = None, seed: int = 0) -> dict:

    s = float(model.meta.get("scale", 1.0)) if scale is None else scale
    return profile((t, *lines(model, t, (seed, k), s)[:2]) for k, t in enumerate(texts))
