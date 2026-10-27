from __future__ import annotations

import ast
import io
import json
import sys
from contextlib import redirect_stdout

from tau2_core import BaseTool, ToolCall

RUN_CODE = "run_code"


class CodeError(Exception):
    pass


class _Stop(Exception):
    ...


def check_ast(code: str) -> None:
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.Lambda, ast.ClassDef,
                             ast.AsyncFunctionDef, ast.Await, ast.Delete)):
            raise CodeError(f"not allowed: {type(node).__name__}")
        name = getattr(node, "attr", None) or getattr(node, "id", None)
        if isinstance(name, str) and name.startswith("_"):
            raise CodeError(f"not allowed: name {name}")


class _Tools:


    def __init__(self, run: "CodeRun"):
        self._run = run

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return lambda **kwargs: self._run.call(name, kwargs)


class CodeRun:
    def __init__(self, genv, call_id: str, max_calls: int, stop_names: frozenset):
        self.genv, self.call_id, self.max_calls, self.stop_names = genv, call_id, max_calls, stop_names
        self.log, self.stopped = [], False

    def call(self, name: str, kwargs: dict):
        if len(self.log) >= self.max_calls:
            raise CodeError(f"call limit {self.max_calls} reached")
        tc = ToolCall(id=f"{self.call_id}.{len(self.log)}", name=name, arguments=kwargs)
        msg = self.genv.get_response(tc)
        self.log.append((tc, msg))
        try:
            out = json.loads(msg.content)
        except ValueError:
            out = msg.content
        if msg.note:
            out = {"blocked": msg.note}
        elif name in self.stop_names:
            self.stopped = True
            raise _Stop
        return out

    def execute(self, code: str, max_lines: int = 20000) -> dict:
        stdout, error, lines = io.StringIO(), None, [0]

        def tracer(frame, event, arg):
            if event == "line" and frame.f_code.co_filename == "<run_code>":
                lines[0] += 1
                if lines[0] > max_lines:
                    raise CodeError("line budget exceeded")
            return tracer

        try:
            check_ast(code)
            prog = compile(code, "<run_code>", "exec")
            old = sys.gettrace()
            sys.settrace(tracer)
            try:
                with redirect_stdout(stdout):
                    exec(prog, {"__builtins__": SAFE_BUILTINS, "tools": _Tools(self)})
            finally:
                sys.settrace(old)
        except _Stop:
            pass
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
        return {"stdout": stdout.getvalue()[-4000:], "error": error,
                "calls": [{"tool": tc.name, "arguments": tc.arguments,
                           **({"blocked": m.note} if m.note else {"result": _short(m.content)})} for tc, m in self.log]}


class CodeTool(BaseTool):


    name = RUN_CODE

    def __init__(self, signatures: str):
        self.signatures = signatures


    def __call__(self, arguments: dict):
        raise RuntimeError("run_code is executed by GatedEnvironment")


def _type(v: dict) -> str:
    if "enum" in v:
        return "|".join(map(str, v["enum"]))
    t = v.get("type", "any")
    return f"list[{_type(v.get('items', {}))}]" if t == "array" else str(t)
