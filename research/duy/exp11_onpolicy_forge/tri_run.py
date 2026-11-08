from __future__ import annotations

import argparse
import json
import os
import runpy
import stat
import sys
from pathlib import Path


def load_env(path: Path) -> dict:
    if path.stat().st_mode & (stat.S_IRWXG | stat.S_IRWXO):
        raise SystemExit(f"{path} must be private (chmod 600)")
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = (s.strip() for s in line.split("=", 1))
            out[k] = v.strip("\"'")
    return out


def absolute_args(rest: list[str]) -> list[str]:

    return [str(Path(v).resolve()) if i and rest[i - 1] in PATH_FLAGS else v for i, v in enumerate(rest)]


def install_capture(src: Path, log: dict) -> None:

    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    from lifemate import agent as agent_mod

    orig_render, orig_start = agent_mod.Agent._render, agent_mod.Agent.start

    def _render(self, ep):
        p = orig_render(self, ep)
        if p is not None:
            msgs, tools = self.messages(ep, ep.level)
            ep._forge_last = (msgs, tools)
            rec = log.setdefault(ep.item["id"], {"id": ep.item["id"], "rounds": [], "env_calls": []})
            rec["rounds"].append({"round": ep.rounds + 1, "level": ep.level, "prompt_tokens": ep.prompt_tokens,
                                  "messages": msgs, "tools": tools})
        return p

    def start(self, item, env, texts):
        ep = orig_start(self, item, env, texts)
        rec = log.setdefault(item["id"], {"id": item["id"], "rounds": [], "env_calls": []})
        orig_call = env.call

        def call(name, args, *x, **kw):
            r = orig_call(name, args, *x, **kw)
            rec["env_calls"].append({"round": ep.rounds, "name": name, "arguments": args})
            return r

        env.call = call
        return ep

    agent_mod.Agent._render, agent_mod.Agent.start = _render, start


def write_log(path: Path, log: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in log.values():
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def run_harness(src: Path, rest: list[str]) -> None:
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    cwd = os.getcwd()
    os.chdir(src.parent)
    sys.argv = [str(src / "run.py"), *rest]
    try:
        runpy.run_path(str(src / "run.py"), run_name="__main__")
    finally:
        os.chdir(cwd)


if __name__ == "__main__":
    main()
