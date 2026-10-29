from __future__ import annotations

import copy
import json
import re
import string


def _uniq(make, taken: set, tries: int = 20):
    for _ in range(tries):
        n = make()
        if n not in taken:
            taken.add(n)
            return n
    return None


def _app_name(app: str, rng) -> str:
    parts = app.split("_")
    r = rng.random()
    if r < 0.25:
        parts = [rng.choice(APP_PREFIX)] + parts
    elif r < 0.5:
        parts = parts + [rng.choice(APP_SUFFIX)]
    elif r < 0.7:
        parts = [p[: rng.randint(3, 5)] for p in parts]
    elif r < 0.85:
        parts = ["".join(parts)]
    else:
        parts = [rng.choice(APP_PREFIX)] + [p[: rng.randint(3, 6)] for p in parts]
    return "_".join(parts)


def _words_syn(name: str, syn: dict, rng, p: float) -> str:
    return "_".join(rng.choice(syn[w]) if w in syn and rng.random() < p else w for w in name.split("_"))


def _camel(name: str) -> str:
    w = name.split("_")
    return w[0] + "".join(x.title() for x in w[1:])


def _param_name(name: str, rng) -> str:
    r = rng.random()
    if r < 0.5:
        n = _words_syn(name, PARAM_SYN, rng, 1.0)
        if n != name:
            return _camel(n) if rng.random() < 0.3 else n
    return _camel(name) if "_" in name else name + rng.choice(["_value", "_param", "Val"])


def _sub_words(text: str, mapping: dict) -> str:
    if not text or not mapping:
        return text
    pat = re.compile(r"(?<![\w.])(" + "|".join(map(re.escape, sorted(mapping, key=len, reverse=True))) + r")(?![\w])")
    return pat.sub(lambda m: mapping[m.group(1)], text)


def _collect_ids(obj, out: set):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, str) and (k == "id" or k.endswith("_id")) and len(v) >= 2:
                out.add(v)
            _collect_ids(v, out)
    elif isinstance(obj, list):
        for x in obj:
            _collect_ids(x, out)


def _remap(obj, idmap: dict):
    if isinstance(obj, dict):
        return {k: _remap(v, idmap) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_remap(x, idmap) for x in obj]
    if isinstance(obj, str) and obj in idmap:
        return idmap[obj]
    return obj


def used_apps(sample: dict) -> set:
    calls = list(sample["label"]["tool_calls"])
    for h in sample.get("history") or []:
        calls += h.get("tool_calls") or []
    apps = set()
    for c in calls:
        apps.add(c["name"].split(".")[0])
        if c["name"] == "sys.ask_missing_info":
            apps.add(str(c["arguments"].get("tool_name", "")).split(".")[0])
    return apps


def _sub_tool_refs(text: str, mapping: dict) -> str:

    if not text:
        return text
    full = {k: v for k, v in mapping.items() if "." in k and not k.endswith(".")}
    prefixes = {k: v for k, v in mapping.items() if k.endswith(".")}
    params = {k: v for k, v in mapping.items() if "." not in k}
    text = _sub_words(text, full)
    for k, v in prefixes.items():
        text = re.sub(r"(?<![\w.])" + re.escape(k) + r"(?=\w)", v, text)
    return _sub_words(text, params)


if __name__ == "__main__":
    import random
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from common.env import load_catalog, load_samples

    cat = load_catalog("train")
    s = load_samples("train")[int(sys.argv[1]) if len(sys.argv) > 1 else 0]
    a, c = augment(s, cat, random.Random(0), sorted({n.split(".")[0] for n in cat} - {"sys"}))
    print(json.dumps({"installed": a["context"]["installed_apps"], "audio_text": a["audio_text"],
                      "label": a["label"]["tool_calls"]}, ensure_ascii=False, indent=1)[:3000])
