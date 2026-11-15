import collections
import json
import re
from pathlib import Path
from datetime import datetime, timedelta
COMPOSED = FREE_TEXT - PLACE - {"expression"}


ISO_DT = re.compile(r"^\d{4}-\d{2}-\d{2}(T\d{2}:\d{2}(:\d{2})?([+-]\d{2}:?\d{2}|Z)?)?$")


PARAM = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.S)


def words(s) -> int:
    return len(str(s).split())


def pval(v: str):
    t = v.strip()
    if t[:1] in "[{" or t in ("true", "false", "null") or re.fullmatch(r"-?\d+(\.\d+)?", t):
        try:
            return json.loads(t)
        except ValueError:
            return v
    return v


def trained_calls(segments) -> list:
    last = segments[-1]
    text = last[0] if isinstance(last, (list, tuple)) else (last.get("text") or last.get("content") or "") if isinstance(last, dict) else str(last)
    return [{"name": m.group(1), "arguments": {k: pval(v) for k, v in PARAM.findall(m.group(2))}} for m in TOOL_CALL.finditer(text)]


from modules.datagen.contracts.authored_batch import GateResult
from modules.datagen.authored_flow.audit import digest
