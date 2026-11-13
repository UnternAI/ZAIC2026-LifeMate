import collections
import json
import sys

from asr_diff_analysis import ARMS, BLOCK_RE, MENTION, arm_view, has, load_traces, norm, segments


def counts(tr, kinds):
    w = a = 0
    for rd in tr["rounds"]:
        m = next((x for x in rd.get("new_messages") or [] if x.get("role") == "assistant"), {})
        for c in m.get("tool_calls") or []:
            n = c.get("function", c).get("name", "")
            if n == "sys.ask_missing_info":
                a += 1
            elif kinds.get(n) == "write":
                w += 1
    return w, a, len(tr.get("loop_cut") or [])


if __name__ == "__main__":
    main()
