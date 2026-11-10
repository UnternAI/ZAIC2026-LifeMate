from __future__ import annotations

import ast
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent
PROMPTS = Path(__file__).resolve().parent / "prompts"
BLIND_MODULES: tuple[str, ...] = ("harness/*.py", "roles/solver.py", "roles/critic.py")
GOLD_NAMES = frozenset({
    "Gold", "Answer", "Blueprint", "BlueprintGen", "CaseSpec", "AuthorNotes", "PlannedCall", "PlannedCallGen",
    "ValueRef", "ValueRefGen", "AskTarget", "AskTargetGen", "EmptyReason", "EmptyReasonGen", "EffectClaimGen",
    "DerivationGen", "HistoryTurnGen", "Cell", "execute_blueprint"})

GOLD_MODULES = ("lmgen.plan", "lmgen.cases", "lmgen.roles.writers", "lmgen.orchestrate", "lmgen.score",
                "lmgen.gates.")


def load_prompt(name: str) -> str:

    path = PROMPTS / f"{name}.md"
    if not path.is_file():
        raise FileNotFoundError(f"role prompt {path} is missing")
    return path.read_text(encoding="utf-8")


def _banned_module(mod: str) -> bool:
    return any(mod == m or mod.startswith(m if m.endswith(".") else m + ".") for m in GOLD_MODULES)


def import_violations(path: Path) -> list[str]:

    out = []
    rel = path.relative_to(PKG.parent) if path.is_relative_to(PKG.parent) else path
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out += [f"{rel}:{node.lineno}: import {a.name}" for a in node.names if _banned_module(a.name)]
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level:
                raise ValueError(f"{rel}:{node.lineno}: relative imports are not allowed in blind modules")
            if _banned_module(mod):
                out.append(f"{rel}:{node.lineno}: from {mod} import ...")
            out += [f"{rel}:{node.lineno}: imports {a.name}" for a in node.names if a.name in GOLD_NAMES]
    return out


def blind_import_violations() -> list[str]:

    files = sorted({f for pat in BLIND_MODULES for f in PKG.glob(pat)})
    return [v for f in files for v in import_violations(f)]
