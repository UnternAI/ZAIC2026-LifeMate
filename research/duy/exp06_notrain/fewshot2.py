from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from typing import Callable, Iterable

ASK = "sys.ask_missing_info"
CHARS_PER_TOKEN = 2.7
BUDGET_CHARS_PER_TOKEN = 2.2


def words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", fold(text))


def feats(text: str, weight: float = 1.0) -> Counter:
    w = words(text)
    c = Counter(w + [a + " " + b for a, b in zip(w, w[1:])])
    return Counter({k: v * weight for k, v in c.items()}) if weight != 1.0 else c


def last_user_turn(sample: dict) -> str:
    for turn in reversed(sample.get("history") or []):
        if turn.get("role") == "user":
            return turn.get("audio_text") or turn.get("text") or ""
    return ""


def last_reply(sample: dict) -> str:
    for turn in reversed(sample.get("history") or []):
        if turn.get("role") == "assistant":
            return turn.get("text") or ""
    return ""


def _jd(x) -> str:
    return json.dumps(x, ensure_ascii=False)


def _scalars(x, out: set) -> set:
    if isinstance(x, dict):
        for v in x.values():
            _scalars(v, out)
    elif isinstance(x, list):
        for v in x:
            _scalars(v, out)
    elif isinstance(x, (str, int, float)) and not isinstance(x, bool):
        out.add(str(x))
    return out


def _is_id_key(k: str) -> bool:
    return k == "id" or k.endswith("_id") or k.endswith("Id")


def _raw_scalars(x, out: list) -> list:
    if isinstance(x, dict):
        for v in x.values():
            _raw_scalars(v, out)
    elif isinstance(x, list):
        for v in x:
            _raw_scalars(v, out)
    elif isinstance(x, (str, int, float)) and not isinstance(x, bool):
        out.append(x)
    return out


def used_values(later_calls: list[dict], catalog: dict) -> set[str]:

    vals: set[str] = set()
    for c in later_calls:
        if c["name"] == ASK:
            continue
        props = ((catalog.get(c["name"]) or {}).get("parameters") or {}).get("properties") or {}
        for p, v in (c.get("arguments") or {}).items():
            pp = props.get(p) or {}
            enum = set(map(str, pp.get("enum") or (pp.get("items") or {}).get("enum") or []))
            for x in _raw_scalars(v, []):
                if pp.get("x-ref"):
                    ok = True
                elif isinstance(x, str):
                    ok = x not in enum and (len(x) >= 6 if x.isdigit() else len(x) >= 3)
                else:
                    ok = abs(x) >= 1000
                if ok:
                    vals.add(str(x))
    return vals


def _has(x, used: set[str]) -> bool:
    return bool(used) and bool(_scalars(x, set()) & used)


def _hint_match(x, hints: list[str]) -> bool:
    if not hints:
        return False
    text = " ".join(fold(s) for s in _scalars(x, set()))
    return any(h in text for h in hints)


def _said(v, req: str) -> bool:

    if not req or not isinstance(v, str) or not 2 <= len(v) <= 40:
        return False
    w = " ".join(words(v))
    return bool(w) and not w.isdigit() and f" {w} " in f" {req} "


def _mentioned(x, req: str) -> bool:

    return bool(req) and any(_said(v, req) for v in _scalars(x, set()))


_TIME_RE = re.compile(r"^\d{4}-\d{2}-\d{2}|^\d{1,2}:\d{2}")
_CODE_RE = re.compile(r"^[a-z0-9]+(?:[_\-.][a-z0-9]+)*$")


def is_conditional(text: str) -> bool:
    return bool(COND_RE.search(unicodedata.normalize("NFC", (text or "").lower())))


def _texts(e: dict, req: str) -> tuple[list, list]:

    said, text = [], []
    for k, v in e.items():
        if _is_id_key(k) or not isinstance(v, str) or not 2 <= len(v) <= 60 or _TIME_RE.match(v):
            continue
        if _said(v, req):
            said.append(k)
        elif not _CODE_RE.match(v):
            text.append(k)
    return said, text


def _view(x, used: set[str], mode: str, req: str = "", times: bool = False):

    if isinstance(x, list):
        return [_view(v, used, mode, req, times) for v in x if _has(v, used)]
    if not isinstance(x, dict):
        return x
    said, text = _texts(x, req)
    keep_txt = set(said) | set(text[:1]) if mode == "narrow" else set(said or text[:1]) if mode == "compare" \
        else set((said + text)[:1])
    small = mode in ("narrow", "compare")
    out = {}
    for k, v in x.items():
        if isinstance(v, (dict, list)):
            if _has(v, used):
                out[k] = _view(v, used, mode, req, times)
            continue
        if v is None:
            continue
        if _is_id_key(k) or str(v) in used:
            out[k] = v
        elif k in keep_txt or mode == "full" and isinstance(v, (str, bool, int, float)) and v != "" \
                or small and (isinstance(v, (bool, int, float)) or isinstance(v, str) and (
                    len(v) <= 20 and _CODE_RE.match(v) or times and _TIME_RE.match(v))):
            out[k] = _cut(v, 40) if isinstance(v, str) else v
    return out


class FewShotBank2:
    K1, B = 1.2, 0.75

    Q_HIST = 0.3
    D_HIST = 0.0
    ASK_MIN = 0.8
    EMPTY_MIN = 0.8


    ASK_TARGET = "likely"
    COVER = (1.0, 3.0, 0.5)
    VOTE_M = 20
    W_DESC = 0.3
    TOOL_MIN = 0.2
    SCOPE_SHARE = 0.4
    SIM_FLOOR = 0.2
    LIKELY_HI = 0.6
    MIN_DEMOS = 2
    COND_X = 1.5


    def _tfidf(self, text: str):
        v = {k: c * self.idf1.get(k, 1.0) for k, c in feats(text).items()}
        return v, math.sqrt(sum(x * x for x in v.values())) or 1.0

    def query(self, sample: dict) -> Counter:
        q = feats(sample.get("audio_text") or "")
        prev = last_user_turn(sample)
        if prev and self.Q_HIST:
            q = q + feats(prev, self.Q_HIST)
        return q

    def bm25(self, q: Counter) -> list[float]:
        sc = [0.0] * len(self.rows)
        k1, b = self.K1, self.B
        for t, qw in q.items():
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i, tf in self.post[t]:
                dl = self.rows[i]["dl"]
                sc[i] += qw * idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / self.avgdl))
        return sc

    def eligible(self, r: dict, allowed: set[str], self_id: str) -> bool:
        if r["id"] == self_id or not r["tools"] <= allowed | {ASK} or not r["need"] <= allowed | {ASK}:
            return False
        return r["beh"] != "empty" or self._scope_ok(r, allowed, self_id)

    def likely_tools(self, q: Counter, allowed: set[str], sc: list[float], self_id: str) -> dict[str, float]:

        cand = [t for t in sorted(allowed) if t in self.tool_tf and t != ASK]
        desc = {t: sum(self.tool_idf.get(w, 0.0) * min(qw, 1.0) for w, qw in q.items() if w in self.tool_tf[t])
                for t in cand}
        top = sorted((i for i in range(len(self.rows)) if self.rows[i]["id"] != self_id and sc[i] > 0),
                     key=lambda i: (-sc[i], self.rows[i]["id"]))[: self.VOTE_M]
        vote = Counter()
        for i in top:
            for t in self.rows[i]["need"] & set(cand):
                vote[t] += sc[i]
        md, mv = max(desc.values(), default=0.0) or 1.0, max(vote.values(), default=0.0) or 1.0
        p = {t: self.W_DESC * desc[t] / md + (1 - self.W_DESC) * vote[t] / mv for t in cand}
        return {t: v for t, v in p.items() if v >= self.TOOL_MIN}

    def _demo_apps(self, r: dict, sid: str) -> set[str]:

        if r["id"] not in self._nbr_cache:
            sc = self.bm25(feats(r["text"]))
            self._nbr_cache[r["id"]] = sorted(
                ((i, sc[i]) for i in range(len(self.rows)) if self.rows[i]["id"] != r["id"] and sc[i] > 0),
                key=lambda x: (-x[1], self.rows[x[0]]["id"]))[: self.VOTE_M + 1]
        top = [(i, v) for i, v in self._nbr_cache[r["id"]] if self.rows[i]["id"] != sid][: self.VOTE_M]
        tot = sum(v for _, v in top) or 1.0
        share = Counter()
        for i, v in top:
            for a in {t.split(".")[0] for t in self.rows[i]["need"]}:
                share[a] += v / tot
        return {a for a, v in share.items() if v >= self.SCOPE_SHARE}

    def _scope_ok(self, r: dict, allowed: set[str], sid: str) -> bool:

        now = {t.split(".")[0] for t in allowed}
        return not any(a in now and a not in r["apps_installed"] for a in self._demo_apps(r, sid))


    def _cover(self, q: Counter, sc: list[float], el: list[int], allowed: set[str], sid: str, k: int) -> list[int]:
        a, c, r_ = self.COVER
        qw = {t: w * self.idf[t] for t, w in q.items() if t in self.idf}
        wq = sum(qw.values()) or 1.0
        like = self.likely_tools(q, allowed, sc, sid)
        wt = sum(like.values()) or 1.0
        smax = max((sc[i] for i in el), default=0.0) or 1.0
        cov_t, cov_tools, chosen = set(), set(), []
        pool = list(el)
        for _ in range(min(k, len(pool))):

            pool = [i for i in pool if sc[i] >= self.SIM_FLOOR * smax
                    or any(v >= self.LIKELY_HI for t, v in like.items()
                           if t in self.rows[i]["tools"] and t not in cov_tools)]
            if not pool:
                break
            def gain(i):
                r = self.rows[i]
                g_terms = sum(w for t, w in qw.items() if t in r["tf"] and t not in cov_t) / wq
                g_tools = sum(v for t, v in like.items() if t in r["tools"] and t not in cov_tools) / wt
                return a * g_terms + c * g_tools + r_ * sc[i] / smax
            best = max(pool, key=lambda i: (gain(i), -i))
            if gain(best) <= 0:
                break
            chosen.append(best)
            pool.remove(best)
            cov_t |= {t for t in qw if t in self.rows[best]["tf"]}
            cov_tools |= self.rows[best]["tools"]
        return chosen


    def format(self, rows: list[dict], name: Callable[[str], str] = lambda n: n) -> str:
        return self.format_rows(rows, name)[0]


    def render(self, sample: dict, allowed: set[str], k: int = 3, name: Callable[[str], str] = lambda n: n,
               catalog: dict | None = None) -> str:
        return self.format(self.pick(sample, allowed, k, catalog), name)


def est_tokens(text: str) -> float:
    return len(text) / CHARS_PER_TOKEN
