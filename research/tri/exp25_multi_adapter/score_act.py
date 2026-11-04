import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
import runtime
from lifemate.speech_verify import SPEECH_TOOL
from lifemate.toolcall import parse_output

ASK = "sys.ask_missing_info"
cat = dict(runtime.load(sys.argv[1])["tools"])


def norm_call(name, args):
    if name == ASK:
        ps = (args or {}).get("params") or [None]
        return f"ask:{(args or {}).get('tool_name')}:{ps[0]}"
    if name == SPEECH_TOOL or cat.get(name, {}).get("kind") == "read":
        return "read"
    return f"write:{name}"


def norm_target(t):
    if t["action"] == "done":
        return "done"
    if t["action"] == "ask":
        return f"ask:{t['tool']}:{t['param']}"
    return norm_call(t["tool"], {})


def of_act(out):
    try:
        return norm_target(json.loads(out.split("<|im_end|>")[0].strip()))
    except (ValueError, KeyError, TypeError):
        return "loi_dinh_dang"


def of_c(out):
    calls, _ = parse_output(out, cat)
    return norm_call(*calls[0]) if calls else "done"


kind = lambda s: s.split(":")[0]
rows = [json.loads(l) for l in open(sys.argv[2], encoding="utf-8")]
