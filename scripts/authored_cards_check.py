from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


def catalog_names(path: Path) -> tuple[dict[str, set[str]], set[str]]:

    apps = json.loads(path.read_text(encoding="utf-8"))["apps"]
    by_app: dict[str, set[str]] = {}
    for app in apps:
        if app.get("id") == "sys":
            continue
        names = {str(app["id"])}
        for tool in app.get("tools") or ():
            names |= {str(tool["name"]), str(tool["name"]).split(".", 1)[-1]}
            for key, prop in ((tool.get("parameters") or {}).get("properties") or {}).items():
                names.add(str(key))
                prop = prop or {}
                names |= {str(v) for v in prop.get("enum") or (prop.get("items") or {}).get("enum") or ()}
                if prop.get("x-ref"):
                    names |= {str(prop["x-ref"]), str(prop["x-ref"]).split(".", 1)[-1]}
        by_app[str(app["id"])] = {n for n in names if n}
    return by_app, set().union(*by_app.values()) if by_app else set()


def state_names(env: Path, apps: set[str] | None) -> tuple[set[str], set[str]]:

    keys: set[str] = set()
    values: set[str] = set()

    def walk(node) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                keys.add(str(k))
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
        elif isinstance(node, str) and len(node.strip()) >= 4:
            values.add(" ".join(node.casefold().split()))

    for path in sorted(env.glob("*/state.json")):
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            continue
        for app, data in state.items():
            if app != "_meta" and (apps is None or app in apps):
                keys.add(str(app))
                walk(data)
    return keys, values


def card_text(cards) -> str:
    out: list[str] = []

    def walk(node) -> None:
        if isinstance(node, dict):
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
        elif isinstance(node, str):
            out.append(node)

    walk(cards)
    return " \n ".join(out).casefold()


def occurs(term: str, text: str) -> bool:
    t = " ".join(term.casefold().split())
    return bool(t) and re.search(rf"(?<![\w]){re.escape(t)}(?![\w])", text) is not None


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cards", required=True, type=Path)
    ap.add_argument("--test-catalog", required=True, type=Path)
    ap.add_argument("--train-catalog", required=True, type=Path)
    ap.add_argument("--test-env", required=True, type=Path)
    ap.add_argument("--train-env", required=True, type=Path)
    args = ap.parse_args(argv[1:])
    test_by_app, test_ids = catalog_names(args.test_catalog)
    train_by_app, train_ids = catalog_names(args.train_catalog)
    targets = set(test_by_app) - set(train_by_app)
    test_keys, test_values = state_names(args.test_env, targets)
    train_keys, _ = state_names(args.train_env, None)
    identifiers = test_ids | test_keys
    train_known = train_ids | train_keys
    raw = args.cards.read_text(encoding="utf-8")
    try:
        cards = json.loads(raw)
    except ValueError:
        import yaml

        cards = yaml.safe_load(raw)
    text = card_text(cards)
    hits = sorted(i for i in identifiers if occurs(i, text))
    specific = [i for i in hits if i not in train_known]
    shared = [i for i in hits if i in train_known]
    values = sorted(v for v in test_values if occurs(v, text))
    non_ascii = sorted({c for c in text if ord(c) > 127})
    report = {
        "cards": len(cards) if isinstance(cards, list) else len(cards.get("families", ())),
        "target_apps": len(targets),
        "identifiers_checked": len(identifiers),
        "values_checked": len(test_values),
        "hits_test_specific": specific,
        "hits_also_in_train": shared,
        "value_hits": values,
        "non_ascii_characters": len(non_ascii),
    }
    print(json.dumps(report, ensure_ascii=False))
    return 1 if specific or values else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
