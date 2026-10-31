import argparse
import json
import re
from collections import Counter
from pathlib import Path


def parse(text: str) -> dict:
    text = re.sub(r"(?s)<think>.*?</think>", "", text)
    m = re.search(r"\{.*\}", text, re.S)
    try:
        d = json.loads(m.group()) if m else {}
    except Exception:
        d = {}
    b = d.get("behaviour") if d.get("behaviour") in ("act", "ask", "empty") else "invalid"
    w = [x for x in d.get("writes") or [] if isinstance(x, str)] if isinstance(d.get("writes"), list) else []
    return {"behaviour": b, "writes": w}


def score(preds: list[dict], golds: list[dict]) -> dict:
    beh = sum(p["behaviour"] == g["behaviour"] for p, g in zip(preds, golds)) / len(golds)
    tp = fp = fn = exact = 0
    conf = Counter()
    for p, g in zip(preds, golds):
        pc, gc = Counter(p["writes"]), Counter(g["writes"])
        tp += sum((pc & gc).values()); fp += sum((pc - gc).values()); fn += sum((gc - pc).values())
        exact += pc == gc and p["behaviour"] == g["behaviour"]
        conf[(g["behaviour"], p["behaviour"])] += 1
    return {"behaviour_acc": round(100 * beh, 1), "write_recall": round(100 * tp / max(tp + fn, 1), 1),
            "write_precision": round(100 * tp / max(tp + fp, 1), 1), "exact": round(100 * exact / len(golds), 1),
            "confusion(gold->pred)": {f"{a}->{b}": n for (a, b), n in sorted(conf.items()) if a != b}}


if __name__ == "__main__":
    main()
