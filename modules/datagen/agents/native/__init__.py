from __future__ import annotations

import ast
from pathlib import Path

PKG = Path(__file__).resolve().parents[2]
PROMPTS = Path(__file__).resolve().parent / "prompts"
_REQUIRED_BLIND_MODULES = frozenset(
    {
        "runtime/episode/adapter.py",
        "runtime/episode/backends.py",
        "runtime/episode/blind.py",
        "runtime/episode/rows.py",
        "graphs/native_episode.py",
        "agents/native/solver.py",
        "agents/native/critic.py",
    }
)


def solver_prompt(cfg) -> str:

    from modules.datagen.agents.prompts.router import AOD_ROUTED

    name = getattr(cfg.roles, "solver_prompt", None) or "teacher_solver"
    if name in AOD_ROUTED or name == "en2_text_onecall_v1":
        return name
    base = load_prompt(name)
    if getattr(cfg.roles, "solver_format_hint", None):
        hint = "solver_format_hint_en" if name == "teacher_solver_en" else "solver_format_hint"
        return base.rstrip("\n") + "\n\n" + load_prompt(hint)
    return base


def speech_prompt(cfg) -> str:

    aod = getattr(cfg.asr, "speech_format", None) == "agree_or_dual_v1"
    if aod and getattr(cfg.roles, "solver_prompt", None) == "teacher_solver_en":
        return load_prompt("teacher_solver_en_speech_aod")
    return ""


def _banned_module(mod: str) -> bool:
    return any(
        mod == m or mod.startswith(m if m.endswith(".") else m + ".")
        for m in GOLD_MODULES
    )


def import_violations(path: Path) -> list[str]:

    out = []
    rel = path.relative_to(PKG.parent) if path.is_relative_to(PKG.parent) else path
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out += [
                f"{rel}:{node.lineno}: import {a.name}"
                for a in node.names
                if _banned_module(a.name)
            ]
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level:
                raise ValueError(
                    f"{rel}:{node.lineno}: relative imports are not allowed in blind modules"
                )
            if _banned_module(mod):
                out.append(f"{rel}:{node.lineno}: from {mod} import ...")
            out += [
                f"{rel}:{node.lineno}: imports {a.name}"
                for a in node.names
                if a.name in GOLD_NAMES
            ]
    return out


def blind_import_violations() -> list[str]:

    files = sorted({f for pat in BLIND_MODULES for f in PKG.glob(pat)})
    missing = _REQUIRED_BLIND_MODULES - {str(path.relative_to(PKG)) for path in files}
    return [
        *(f"blind_scope_missing:{name}" for name in sorted(missing)),
        *(v for f in files for v in import_violations(f)),
    ]
