from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter


def _feats(text: str) -> Counter:
    w = re.findall(r"[^\W_]+", _fold(text))
    return Counter(w + [a + " " + b for a, b in zip(w, w[1:])])


class FewShotBank:
    def __init__(self, samples: list[dict], exclude_ids: set[str] = frozenset(), exclude_apps: set[str] = frozenset()):
        self.rows = []
        for s in samples:
            calls = s["label"]["tool_calls"]
            if s["id"] in exclude_ids or {c["name"].split(".")[0] for c in calls} & exclude_apps:
                continue
            self.rows.append({"id": s["id"], "text": s["audio_text"], "calls": calls,
                              "tools": {c["name"] for c in calls}, "multi_turn": bool(s.get("history"))})
        df = Counter(k for r in self.rows for k in _feats(r["text"]))
        n = len(self.rows)
        self.idf = {k: math.log((n + 1) / (v + 1)) + 1 for k, v in df.items()}
        for r in self.rows:
            r["vec"], r["norm"] = self._vec(r["text"])

    def _vec(self, text: str):
        v = {k: c * self.idf.get(k, 1.0) for k, c in _feats(text).items()}
        return v, math.sqrt(sum(x * x for x in v.values())) or 1.0

    def select(self, text: str, allowed: set[str], k: int = 3) -> list[dict]:
        if k <= 0 or not self.rows:
            return []
        q, qn = self._vec(text)
        scored = [(sum(w * r["vec"].get(t, 0.0) for t, w in q.items()) / (qn * r["norm"]), r)
                  for r in self.rows if r["tools"] <= allowed]
        scored.sort(key=lambda x: -x[0])
        return [r for _, r in scored[:k]]
