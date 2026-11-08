from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from typing import Optional

FUZZY_THRESHOLD = 0.6


def _tokens(v, fold: bool = False) -> list[str]:
    s = unicodedata.normalize("NFC", str(v)).lower()
    if fold:
        s = unicodedata.normalize("NFD", s).replace(chr(0x111), "d")
        s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return re.findall(r"\w+", s)


def token_f1(a, b, fold: bool = False) -> float:
    ta, tb = Counter(_tokens(a, fold)), Counter(_tokens(b, fold))
    na, nb = sum(ta.values()), sum(tb.values())
    if na == 0 or nb == 0:
        return 1.0 if na == nb else 0.0
    both = sum((ta & tb).values())
    if both == 0:
        return 0.0
    p, r = both / na, both / nb
    return 2 * p * r / (p + r)


def same_value(a, b) -> bool:

    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same_value(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same_value(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def fuzzy_keys(catalog: dict, tool: str) -> frozenset:
    props = ((catalog.get(tool) or {}).get("parameters") or {}).get("properties") or {}
    return frozenset(k for k, v in props.items() if isinstance(v, dict) and v.get("x-match") == "fuzzy")


def calls_match(pred: dict, gold: dict, catalog: dict, fold: bool = False, typed: bool = True) -> bool:
    if pred.get("name") != gold.get("name"):
        return False
    pa, ga = pred.get("arguments") or {}, gold.get("arguments") or {}
    fz = fuzzy_keys(catalog, gold["name"])
    for k in set(pa) | set(ga):
        if k in fz:
            if k not in pa or k not in ga or token_f1(pa[k], ga[k], fold) <= FUZZY_THRESHOLD:
                return False
        elif k not in pa or k not in ga or not (same_value(pa[k], ga[k]) if typed else pa[k] == ga[k]):
            return False
    return True


def adjacency(pred_calls: list, gold_calls: list, catalog: dict, fold: bool = False, typed: bool = True) -> list[list[int]]:
    return [[j for j, g in enumerate(gold_calls) if calls_match(p, g, catalog, fold, typed)] for p in pred_calls]


def max_matching(adj: list[list[int]], n_gold: int) -> tuple[int, dict]:

    owner = [-1] * n_gold

    def augment(i: int, seen: set) -> bool:
        for j in adj[i]:
            if j in seen:
                continue
            seen.add(j)
            if owner[j] < 0 or augment(owner[j], seen):
                owner[j] = i
                return True
        return False

    size = sum(augment(i, set()) for i in range(len(adj)))
    return size, {i: j for j, i in enumerate(owner) if i >= 0}


def greedy_matching(adj: list[list[int]], n_gold: int) -> tuple[int, dict]:

    used, pairs = set(), {}
    for i, js in enumerate(adj):
        for j in js:
            if j not in used:
                used.add(j)
                pairs[i] = j
                break
    return len(pairs), pairs


def match(pred_calls: list, gold_calls: list, catalog: dict, matching: str = "max", fold: bool = False,
          typed: bool = True) -> tuple[int, dict]:
    adj = adjacency(pred_calls, gold_calls, catalog, fold, typed)
    return (max_matching if matching == "max" else greedy_matching)(adj, len(gold_calls))


def score_sample(pred_calls: list, pred_hash: Optional[str], gold_calls: list, gold_hash: Optional[str],
                 catalog: dict, matching: str = "max", fold: bool = False, typed: bool = True) -> float:
    pred_calls, gold_calls = list(pred_calls or []), list(gold_calls or [])
    if not gold_calls:
        return 1.0 if not pred_calls else 0.0
    if pred_hash is None or pred_hash != gold_hash:
        return 0.0
    m, _ = match(pred_calls, gold_calls, catalog, matching, fold, typed)
    if m == 0:
        return 0.0
    return 2.0 * m / (len(pred_calls) + len(gold_calls))


class Replayer:


    def __init__(self, split: str = "train"):
        self.split = split
        self.cache: dict[tuple, str] = {}
        self.replays = 0

    def hash(self, sample_id: str, calls: list) -> str:
        key = (sample_id, json.dumps(calls, sort_keys=True, ensure_ascii=False))
        if key not in self.cache:
            from common.env import new_env

            env = new_env(self.split, sample_id)
            try:
                for c in calls:
                    env.call(c["name"], c.get("arguments") or {})
                self.cache[key] = env.get_state_hash()
            except Exception as e:
                self.cache[key] = f"ERROR:{type(e).__name__}"
            self.replays += 1
        return self.cache[key]
