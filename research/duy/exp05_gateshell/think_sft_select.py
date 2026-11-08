from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import gs_common
from gs_common import OUTPUTS, holdout0_ids


def current_turns(messages: list[dict]) -> list[dict]:

    last_user = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
    return [m for m in messages[last_user + 1:] if m.get("role") == "assistant"]


ASK_MODEL = "sys__ask_missing_info"


def canon_ask(r: dict, msgs: list[dict]):

    pred = r.get("pred") or []
    if not pred or pred[-1]["name"] != "sys.ask_missing_info":
        return None
    tn = (pred[-1].get("arguments") or {}).get("tool_name")
    if not isinstance(tn, str) or "__" not in tn:
        return None
    fixed_tn = tn.replace("__", ".", 1)
    new_pred = pred[:-1] + [{"name": pred[-1]["name"], "arguments": {**pred[-1]["arguments"], "tool_name": fixed_tn}}]
    new_msgs = json.loads(json.dumps(msgs))
    for m in new_msgs:
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            if fn.get("name") == ASK_MODEL:
                args = json.loads(fn["arguments"]) if isinstance(fn.get("arguments"), str) else fn.get("arguments")
                if isinstance(args, dict) and args.get("tool_name") == tn:
                    args["tool_name"] = fixed_tn
                    fn["arguments"] = json.dumps(args, ensure_ascii=False) if isinstance(fn.get("arguments"), str) else args
    return new_pred, new_msgs


if __name__ == "__main__":
    main()
