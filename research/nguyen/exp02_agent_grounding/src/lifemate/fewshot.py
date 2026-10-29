from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path


def _feats(text: str) -> Counter:
    w = re.findall(r"[^\W_]+", _fold(text))
    return Counter(w + [a + " " + b for a, b in zip(w, w[1:])])


class FewShotBank:
    def __init__(self, train_jsonl: Path, exclude_ids: set[str] | None = None, exclude_apps: set[str] | None = None):
        exclude_ids, exclude_apps = exclude_ids or set(), exclude_apps or set()
        self.rows = []
        with open(train_jsonl, encoding="utf-8") as f:
            for line in f:
                x = json.loads(line)
                calls = x["label"]["tool_calls"]
                apps = {c["name"].split(".")[0] for c in calls}
                if x["id"] in exclude_ids or apps & exclude_apps:
                    continue
                self.rows.append({"id": x["id"], "text": x["audio_text"], "calls": calls,
                                  "tools": {c["name"] for c in calls}, "multi_turn": bool(x["history"])})
        df = Counter(k for r in self.rows for k in _feats(r["text"]))
        n = len(self.rows)
        self.idf = {k: math.log((n + 1) / (v + 1)) + 1 for k, v in df.items()}
        for r in self.rows:
            r["vec"], r["norm"] = self._vec(r["text"])

    def _vec(self, text: str):
        v = {k: c * self.idf.get(k, 1.0) for k, c in _feats(text).items()}
        return v, math.sqrt(sum(x * x for x in v.values())) or 1.0

    def select(self, text: str, allowed: set[str], k: int = 3, exclude_id: str | None = None) -> list[dict]:
        if k <= 0 or not self.rows:
            return []
        q, qn = self._vec(text)
        scored = []
        for r in self.rows:
            if r["id"] == exclude_id or not r["tools"] <= allowed:
                continue
            s = sum(w * r["vec"].get(t, 0.0) for t, w in q.items()) / (qn * r["norm"])
            scored.append((s, r))
        scored.sort(key=lambda x: -x[0])
        return [r for _, r in scored[:k]]
