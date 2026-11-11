from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from modules.agent.v75.toolcall import parse_output


def _valid_call_body(body):

    if body.lstrip().startswith('<function='):
        function = re.fullmatch(r'<function=([^>\s]+)>\s*(.*?)\s*</function>', body.strip(), re.S)
        if not function: return False
        inner = function.group(2)
        pattern = re.compile(r'<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>', re.S)
        parameters = pattern.findall(inner)
        if len({k for k, _ in parameters}) != len(parameters): return False
        return not pattern.sub('', inner).strip()
    try:
        obj = json.loads(body)
        if not isinstance(obj, dict) or not isinstance(obj.get('name'), str) or not obj['name'].strip(): return False
        args = obj.get('arguments', obj.get('parameters', {}))
        if isinstance(args, str): args = json.loads(args)
        return isinstance(args, dict)
    except (ValueError, TypeError):
        return False


if __name__ == "__main__":
    main()
