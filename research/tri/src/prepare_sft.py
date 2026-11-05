from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lifemate.agent import Agent, AgentConfig
from lifemate.asr import load_cache
from lifemate.data import load_catalog, load_split, tools_from_catalog
from lifemate.fewshot import FewShotBank
from lifemate.llm import TokenizerOnly
from lifemate.prompt import dump_result
from lifemate.textnorm import align, key, norm
from lifemate.speech_verify import SPEECH_SPEC, SPEECH_TOOL, SpeechVerifier, candidates_from_result


def gold_fixes(asr: str, gold: str, limit: int = 3) -> list[dict]:

    out, ra, rb = [], [], []

    def flush():
        if ra and rb and len(ra) <= 3 and len(rb) <= 3 and not ({*ra, *rb} & NUM_NEG):
            out.append({"from": " ".join(ra), "to": " ".join(rb)})
        ra.clear(); rb.clear()

    for op, g, h in align(norm(gold), norm(asr), key):
        if op == "=":
            flush()
        else:
            if h: ra.append(h)
            if g: rb.append(g)
    flush()
    return out[:limit]


def merge(steps: list[tuple]):

    segs, pos = [], 0
    for i, (p, c, *_) in enumerate(steps):
        prev = p[:pos]
        if i and not p.startswith(prev):
            return None
        segs.append([p[pos:], 0])
        segs.append([c, 1])
        pos = len(p) + len(c)
        if i + 1 < len(steps) and not steps[i + 1][0].startswith(p + c):
            return None
    return segs


if __name__ == "__main__":
    main()
