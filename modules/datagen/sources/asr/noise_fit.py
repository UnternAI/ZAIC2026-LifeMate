from __future__ import annotations

import json
from collections import Counter
from collections import defaultdict
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import Iterable
from typing import Sequence

import numpy as np

from modules.datagen.sources.asr.base import speech_modules
from modules.datagen.sources.asr.base import to_spoken
from modules.datagen.contracts.native import canonical_hash

HYPOTHESES = ("main", "alt_whisper")
MAX_RULE_P = (
    0.9
)
MAX_DST = 6


def spoken_tokens(text: str) -> list[str]:

    return to_spoken(text).split()


@dataclass(frozen=True)
class HypTable:


    wer: float
    n_ref: int
    rules: dict[str, dict]


@dataclass(frozen=True)
class NoiseModel:


    tables: dict[str, HypTable]
    max_ngram: int = 3
    meta: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        return {
            "max_ngram": self.max_ngram,
            "meta": self.meta,
            "tables": {
                h: {"wer": t.wer, "n_ref": t.n_ref, "rules": t.rules}
                for h, t in self.tables.items()
            },
        }

    @classmethod
    def from_json(cls, doc: dict) -> NoiseModel:
        return cls(
            {
                h: HypTable(t["wer"], t["n_ref"], t["rules"])
                for h, t in doc["tables"].items()
            },
            doc["max_ngram"],
            doc.get("meta", {}),
        )

    def save(self, path: Path) -> None:
        Path(path).write_text(
            json.dumps(self.to_json(), ensure_ascii=False, sort_keys=True, indent=1),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> NoiseModel:
        return cls.from_json(json.loads(Path(path).read_text(encoding="utf-8")))

    def digest(self) -> str:
        return canonical_hash(self.to_json())

    def draws(
        self, n_tokens: int, seed: int | Sequence[int]
    ) -> tuple[np.ndarray, np.ndarray]:

        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed)))
        return rng.random((n_tokens, self.max_ngram)), rng.random(n_tokens)

    def apply(
        self,
        tokens: Sequence[str],
        hyp: str,
        draws: tuple[np.ndarray, np.ndarray],
        scale: float = 1.0,
    ) -> list[str]:

        rules = self.tables[hyp].rules
        u, v = draws
        out: list[str] = []
        i = 0
        while i < len(tokens):
            for n in range(min(self.max_ngram, len(tokens) - i), 0, -1):
                rule = rules.get(" ".join(tokens[i : i + n]))
                if rule and u[i, n - 1] < min(MAX_RULE_P, rule["p"] * scale):
                    out += _pick(rule["to"], float(v[i])).split()
                    i += n
                    break
            else:
                out.append(tokens[i])
                i += 1
        return out


def _pick(options: dict[str, int], x: float) -> str:

    total = sum(options.values())
    acc = 0.0
    for dst, c in sorted(options.items()):
        acc += c / total
        if x < acc:
            return dst
    return dst


def _edits(
    ref: list[str], hyp: list[str]
) -> tuple[int, list[tuple[list[str], list[str]]]]:

    _, tn, _ = speech_modules()
    ops = tn.align(ref, hyp)
    segs, i = [], 0
    while i < len(ops):
        if ops[i][0] == "=":
            i += 1
            continue
        j = i
        while j < len(ops) and ops[j][0] != "=":
            j += 1
        segs.append(
            ([t for _, t, _ in ops[i:j] if t], [t for _, _, t in ops[i:j] if t])
        )
        i = j
    return sum(op != "=" for op, _, _ in ops), segs


def _fit_table(
    pairs: Iterable[tuple[str, str]], max_ngram: int, min_occ: int
) -> HypTable:
    edits: dict[str, Counter] = defaultdict(Counter)
    occ: Counter = Counter()
    n_ref = n_err = 0
    for ref_text, hyp_text in pairs:
        ref, hyp = spoken_tokens(ref_text), spoken_tokens(hyp_text)
        n_ref += len(ref)
        errs, segs = _edits(ref, hyp)
        n_err += errs
        for n in range(1, max_ngram + 1):
            occ.update(" ".join(ref[i : i + n]) for i in range(len(ref) - n + 1))
        for src, dst in segs:
            if 1 <= len(src) <= max_ngram and len(dst) <= MAX_DST:
                edits[" ".join(src)][" ".join(dst)] += 1
    rules = {
        s: {"p": min(1.0, sum(c.values()) / occ[s]), "to": dict(c.most_common(8))}
        for s, c in edits.items()
        if occ[s] >= min_occ
    }
    return HypTable(n_err / max(1, n_ref), n_ref, rules)


def fit_noise(
    pairs_main: Iterable[tuple[str, str]],
    pairs_alt: Iterable[tuple[str, str]],
    *,
    max_ngram: int = 3,
    min_occ: int = 2,
    meta: dict | None = None,
) -> NoiseModel:

    tables = {
        "main": _fit_table(pairs_main, max_ngram, min_occ),
        "alt_whisper": _fit_table(pairs_alt, max_ngram, min_occ),
    }
    return NoiseModel(tables, max_ngram, dict(meta or {}))


def simulated_wer(
    model: NoiseModel, texts: Iterable[str], hyp: str, scale: float, seed: int = 0
) -> float:

    err = tot = 0
    for k, text in enumerate(texts):
        clean = spoken_tokens(text)
        noisy = model.apply(clean, hyp, model.draws(len(clean), (seed, k)), scale)
        err += _edits(clean, noisy)[0]
        tot += len(clean)
    return err / max(1, tot)


def calibrate_scale(
    model: NoiseModel,
    texts: Sequence[str],
    hyp: str = "main",
    *,
    target_wer: float | None = None,
    grid: Sequence[float] = (0.6, 0.8, 1.0, 1.3, 1.6, 2.0, 2.5, 3.0),
) -> float:

    target = model.tables[hyp].wer if target_wer is None else target_wer
    return min(grid, key=lambda s: abs(simulated_wer(model, texts, hyp, s) - target))
