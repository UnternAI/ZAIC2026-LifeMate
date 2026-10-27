from __future__ import annotations

import ast
import io
import json
import sys
from contextlib import redirect_stdout

import tau2_setup
from tau2.data_model.message import ToolCall
from tau2.environment.tool import BaseTool

RUN_CODE = "run_code"


class CodeError(Exception):
    pass


class _Stop(Exception):
    ...


STRAIGHT_STMTS = (ast.Assign, ast.AnnAssign, ast.Expr)
BRANCHING = (ast.For, ast.AsyncFor, ast.While, ast.If, ast.IfExp, ast.Try, ast.With, ast.FunctionDef, ast.Return,
             ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.Break, ast.Continue)


def check_ast(code: str, straight: bool = False) -> None:

    tree = ast.parse(code)
    if straight:
        for stmt in tree.body:
            if not isinstance(stmt, STRAIGHT_STMTS):
                raise CodeError(f"lite: only assignments and calls, got {type(stmt).__name__}")
        for node in ast.walk(tree):
            if isinstance(node, BRANCHING):
                raise CodeError(f"lite: not allowed: {type(node).__name__}")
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
    def __init__(self, genv, call_id: str, max_calls: int, stop_names: frozenset, straight: bool = False):
        self.genv, self.call_id, self.max_calls, self.stop_names = genv, call_id, max_calls, stop_names
        self.straight = straight
        self.log, self.stopped = [], False

    def call(self, name: str, kwargs: dict):
        if len(self.log) >= self.max_calls:
            raise CodeError(f"call limit {self.max_calls} reached")
        tc = ToolCall(id=f"{self.call_id}.{len(self.log)}", name=name, arguments=kwargs)
        msg = self.genv.get_response(tc)
        why = self.genv.last_block if msg.execution_status == "rejected" else None
        self.log.append((tc, msg, why))
        try:
            out = json.loads(msg.content)
        except ValueError:
            out = msg.content
        if why:
            out = {"blocked": why}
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
            check_ast(code, self.straight)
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
                           **({"blocked": why} if why else {"result": _short(m.content)})} for tc, m, why in self.log]}


class CodeTool(BaseTool):


    name: str = RUN_CODE
    signatures: str
    straight: bool = False


    def _call(self, **kwargs):
        raise RuntimeError("run_code is executed by GatedEnvironment")


def _type(v: dict) -> str:
    if "enum" in v:
        return "|".join(map(str, v["enum"]))
    t = v.get("type", "any")
    return f"list[{_type(v.get('items', {}))}]" if t == "array" else str(t)


def example_args(tool) -> dict:

    keys = list(tool.required)
    if tool.one_of:
        first = tool.one_of[0]
        keys += [k for k in (first if isinstance(first, list) else [first]) if k not in keys]
    return {k: example_value(k, tool.props.get(k, {})) for k in keys}


def example(tool, style: str = "python") -> str:
    args = example_args(tool)
    if style == "json":
        return json.dumps({"name": tool.name, "arguments": args}, ensure_ascii=False)
    return f"tools.{tool.name}(" + ", ".join(f"{k}={v!r}" for k, v in args.items()) + ")"


def signatures(tools, examples: bool = True, style: str = "python") -> str:
    lines = []
    for t in tools:
        lines.append(signature(t) + (f" | vd: {example(t, style)}" if examples else ""))
    return "\n".join(lines)
