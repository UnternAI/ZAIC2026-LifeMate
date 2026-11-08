from __future__ import annotations

import json
import re
from pathlib import Path

from .data import read_wav
from .phone_fix import PHONE_RE, digit_spans, fix_phone, known_numbers
from .vi_normalize import DIGITS, _tok, annotate

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
NUM_WORDS = [w for w in DIGITS if w not in ("lăm", "nhăm", "mốt", "tư")]


def _ptype(spec: dict, k: str) -> str:
    p = ((spec.get("parameters") or {}).get("properties") or {}).get(k, {})
    if p.get("x-match") == "fuzzy" or "x-ref" in p or "enum" in p:
        return "skip"
    if p.get("type") in ("integer", "number"):
        return "number"
    if isinstance(p.get("format"), str) and ("date" in p["format"] or "time" in p["format"]):
        return "datetime"
    return "string"


class ArgVerifier:
    def __init__(self, scorer, split_dir: Path, margin: float = 2.0):
        self.scorer, self.split_dir, self.margin = scorer, Path(split_dir), margin

    def _audio(self, item: dict, toks: list[str], st: dict):
        if "E" not in st:
            st["E"] = self.scorer.encode(read_wav(self.split_dir / item["audio"]))
            st["s0"] = self.scorer.score(st["E"], " ".join(toks))
        return st["E"], st["s0"]

    def _repeat(self, item, toks, now, kind, v, st):

        base = annotate(" ".join(toks), now)
        cands = {}
        for i, w in enumerate(toks):
            if w not in NUM_WORDS:
                continue
            alt = toks[:i + 1] + [w] + toks[i + 1:]
            hints = annotate(" ".join(alt), now)
            for kd in (("date", "datetime") if kind == "datetime" else ("number",)):
                b0 = [h.value for h in base if h.kind == kd]; b1 = [h.value for h in hints if h.kind == kd]
                if len(b0) != len(b1):
                    continue
                for h0, h1 in zip(b0, b1):
                    if h0 == h1:
                        continue
                    if kind == "datetime" and isinstance(v, str) and v[:10] == h0[:10]:
                        new = h1[:10] + v[10:]
                    elif kind == "number" and str(v) == h0:
                        new = int(h1) if h1.isdigit() else None
                    else:
                        continue
                    if new is not None and new != v:
                        cands.setdefault(json.dumps(new), (new, alt))
        if not cands:
            return None, None
        E, s0 = self._audio(item, toks, st)
        scored = sorted(((self.scorer.score(E, " ".join(alt)) - s0, new) for new, alt in cands.values()),
                        key=lambda t: -t[0])
        d, new = scored[0]
        second = scored[1][0] if len(scored) > 1 else 0.0
        info = {"delta": round(d, 2), "margin": round(d - max(second, 0.0), 2), "n": len(cands)}
        return (new if d >= self.margin and d - max(second, 0.0) >= self.margin else None), info

    def fix(self, item: dict, query: str, spec: dict, args: dict, evidence: str, st: dict) -> tuple[dict, list[dict]]:

        if not isinstance(args, dict):
            return args, []
        toks, now, out, log = _tok(query), item["context"]["current_time"], dict(args), []
        for k, v in args.items():
            t = _ptype(spec, k)
            if t == "skip":
                continue
            if isinstance(v, str) and re.fullmatch(r"0\d{8,12}", v) and len(v) != 11:
                spans = [s for s in digit_spans(toks) if s[2] == v] or [s for s in digit_spans(toks) if PHONE_RE.fullmatch(s[2])]
                E = self._audio(item, toks, st)[0] if spans else None
                r = fix_phone(v, set(PHONE_RE.findall(evidence)), self.scorer if spans else None, E, toks,
                              spans[0][:2] if spans else None)
                if r["source"] in ("tool", "audio"):
                    out[k] = r["value"]; log.append({"arg": k, "check": "phone", "from": v, "to": r["value"], "source": r["source"]})

            elif t in ("datetime", "number") or (t == "string" and isinstance(v, str) and re.match(r"\d{4}-\d{2}-\d{2}", v)):
                new, info = self._repeat(item, toks, now, "number" if t == "number" else "datetime", v, st)
                if new is not None:
                    out[k] = new; log.append({"arg": k, "check": "repeat", "from": v, "to": new, **info})
                elif info:
                    log.append({"arg": k, "check": "repeat", "from": v, "kept": True, **info})
        return out, log
