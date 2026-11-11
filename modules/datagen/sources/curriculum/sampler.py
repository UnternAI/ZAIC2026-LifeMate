from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from modules.datagen.sources.curriculum.cells import Cell
from modules.datagen.sources.curriculum.cells import largest_remainder

EPS = 1e-6


@dataclass(frozen=True)
class CellStats:


    student_fail: (
        float
    )
    teacher_pass: float
    n: int

    @property
    def ratio(self) -> float:
        return self.student_fail / max(self.teacher_pass, EPS)


def load_cell_stats(path: str | Path) -> dict[str, CellStats]:

    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    return {
        k: CellStats(float(v["student_fail"]), float(v["teacher_pass"]), int(v["n"]))
        for k, v in doc.items()
    }


class Sampler:
    def __init__(
        self,
        table: dict[Cell, int],
        rng: np.random.Generator,
        bounds: tuple[float, float] = (0.5, 2.0),
    ):
        self.table = {c: n for c, n in table.items() if n > 0}
        self.rng, self.bounds = rng, bounds

    def draw(self, n: int) -> list[Cell]:

        cells = [
            c for c in sorted(self.table, key=Cell.key) for _ in range(self.table[c])
        ]
        order = self.rng.permutation(len(cells))
        return [cells[i] for i in order[: min(n, len(cells))]]

    def reweight(self, stats: Mapping[str, CellStats]) -> None:

        lo, hi = self.bounds
        by_beh: dict[str, list[Cell]] = {}
        for c in self.table:
            by_beh.setdefault(c.behaviour, []).append(c)
        out: dict[Cell, int] = {}
        for cells in by_beh.values():
            total = sum(self.table[c] for c in cells)
            weights = {
                c.key(): self.table[c]
                * (
                    float(np.clip(stats[c.key()].ratio, lo, hi))
                    if c.key() in stats
                    else 1.0
                )
                for c in cells
            }
            counts = largest_remainder(weights, total)
            out.update({c: counts[c.key()] for c in cells if counts[c.key()] > 0})
        self.table = out
