from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import gs_common
from lifemate import ASK, real_name

import gates
from gs_registry import flags, hook

DATA = Path(__file__).resolve().parent / "g3_0_nemo_vi"
MIN_RUN, MAX_RUN = 9, 12

PHONE_SHAPE = re.compile(r"^\+?[\d .\-]{9,15}$")


JOIN_PUNCT = ",.-"


def _load_tsv(name: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in (DATA / name).read_text(encoding="utf-8").splitlines():
        if line.strip():
            word, digit = line.split("\t")
            out[unicodedata.normalize("NFC", word.strip().lower())] = digit.strip()
    return out


@dataclass(frozen=True)
class Run:
    digits: str
    start: int
    end: int
    country: bool = False


def _joins(gap: str, a: str, b: str) -> bool:

    core = gap.strip()
    if not core:
        return True
    if len(core) != 1 or core not in JOIN_PUNCT:
        return False
    if core == "-":
        return True
    after = gap[gap.index(core) + 1:]
    if not after:
        return True
    return a == "word" and b == "word"


def spoken_numbers(texts: list[str]) -> Optional[list[str]]:

    seen: dict[str, None] = {}
    for text in texts:
        for r in digit_runs(text):
            if r.country:
                return None
            if MIN_RUN <= len(r.digits) <= MAX_RUN:
                seen.setdefault(r.digits)
    return list(seen)


def digits_of(v: str) -> str:
    return re.sub(r"\D", "", v)


def phone_params(t, args: dict) -> list[str]:

    out = []
    for k, v in args.items():
        p = t.props.get(k)
        if not isinstance(v, str) or not isinstance(p, dict):
            continue
        if p.get("type") not in (None, "string") or "enum" in p or p.get("x-ref") or p.get("x-match") == "fuzzy":
            continue
        if gates.is_window_param(p):
            continue
        if PHONE_SHAPE.match(v) and len(digits_of(v)) >= 6:
            out.append(k)
    return out


@hook
class G3PhoneDigits(gates.Gate):
    name, flag, order = "g3_0_phone_digits", "g3_0_phone_digits", 21

    @classmethod
    def enabled(cls, args) -> bool:
        return bool(getattr(args, "g3_0_phone_digits", False))

    def __init__(self, args, sample):
        super().__init__(args, sample)
        self._number: Optional[str] = None
        self._done = False


    def rewrite(self, gate, call):
        if real_name(call.name) == ASK or not isinstance(call.arguments, dict):
            return None
        t = gate.catalog.get(call.name)
        if t is None or t.kind != "write":
            return None
        ks = phone_params(t, call.arguments)
        if len(ks) != 1:
            return None
        number = self.spoken()
        if number is None:
            return None
        k = ks[0]
        value = call.arguments[k]
        if value == number:
            return None
        return call.model_copy(update={"arguments": {**call.arguments, k: number}})
