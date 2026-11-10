import json, subprocess, sys, time, os

STOP = float(sys.argv[1]) if len(sys.argv) > 1 else 27.0
RATE = 4.3


def running_apps():
    try:
        rows = json.loads(sh("app", "list", "--json"))
        return [r for r in rows if str(r.get("State", r.get("state", ""))).lower() in ("deployed", "running", "ephemeral")
                and int(r.get("Tasks", r.get("tasks", 0)) or 0) > 0]
    except Exception:
        return []


seen, last_print, t_run = {}, -1.0, {}
