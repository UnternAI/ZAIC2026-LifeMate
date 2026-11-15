from __future__ import annotations

import asyncio
import dataclasses
import json
import shutil
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any

from modules.datagen.contracts.native import canonical_hash
from modules.datagen.sources.authored.pack import MANIFEST
from modules.datagen.sources.authored.pack import ROLES
from modules.datagen.sources.authored.pack import STAGES
from modules.datagen.sources.authored.pack import AuthoredPack
from modules.datagen.sources.authored.pack import PackError
from modules.datagen.sources.authored.pack import PackIssue
from modules.datagen.sources.authored.pack import parse_slot
from modules.datagen.sources.authored.source import AuthoredFamiliesSource
from modules.datagen.sources.authored.source import slot_of
from modules.datagen.sources.base import Rejection

if TYPE_CHECKING:
    from modules.datagen.sources.authored.lints import PublicSelectionAuthority
    from modules.datagen.contracts.episodes.work import CaseSpec
    from modules.datagen.sources.base import PlanRow
    from modules.datagen.sources.curriculum.blueprint import FeedbackIssue
    from modules.datagen.sources.synthetic.apps import Authored
    from modules.datagen.sources.synthetic.apps import Family
    from modules.datagen.world.appspec import AppSpec
    from modules.datagen.world.state import WorldSpec

Lint = Callable[["CheckState"], list[PackIssue]]
STAGE_LINTS: dict[str, list[Lint]] = {stage: [] for stage in STAGES}


class NullLedger:


    def bind_attempt(self, attempt_id: str, plan_id: str) -> None:
        return None

    def set_slot(self, plan_id: str, status: str, **fields: Any) -> None:
        return None


@dataclass
class CheckCtx:


    cfg: Any
    recipe: Any
    run: Any
    ledger: NullLedger
    blobs: Any
    rt: Any
    deny: Any
    asr: dict[str, Any]
    gate_extra: dict[str, Any]

    def renderer(self) -> Any:

        return SimpleNamespace(count_tokens=len)


@dataclass
class SlotResult:


    key: str
    ref: str
    row: PlanRow
    flow: str | None
    twin: bool
    installed: list[str] = field(default_factory=list)
    authored: list[Authored] = field(default_factory=list)
    cases: list[tuple[Authored, int, CaseSpec]] = field(default_factory=list)
    report: dict = field(default_factory=dict)


@dataclass
class CheckState:


    pack: AuthoredPack
    source: AuthoredFamiliesSource | None = None
    ctx: CheckCtx | None = None
    family: Family | None = None
    roles: dict[str, str] = field(default_factory=dict)
    kinds: dict[str, str] = field(default_factory=dict)
    specs: dict[str, AppSpec] = field(default_factory=dict)
    worlds: dict[int, WorldSpec] = field(default_factory=dict)
    rows: list[PlanRow] = field(default_factory=list)
    slots: dict[str, SlotResult] = field(default_factory=dict)
    links: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    selection_authority: PublicSelectionAuthority | None = None


def check_context(cfg: Any, out: Path, pack: AuthoredPack, notes: list[str]) -> CheckCtx:

    from modules.datagen.runtime.environments.catalog import CatalogRuntime
    from modules.datagen.runtime.storage.episode_store.blobs import BlobStore

    rt = CatalogRuntime(catalog_form=cfg.c2_authored_catalog_form)
    rt.synth_hash = cfg.gates.synth_hash
    rt.temporal_spoken = bool(cfg.gates.temporal_spoken)
    from modules.datagen.sources.asr.base import set_speech_format

    set_speech_format(cfg.asr.speech_format)
    digest = canonical_hash({"authored_check": pack.identity(cfg.c2_authored_select)})
    return CheckCtx(
        cfg=cfg,
        recipe=SimpleNamespace(digest=lambda: digest, config_hash=digest, served_models={}),
        run=SimpleNamespace(apps=out / "work" / "apps"),
        ledger=NullLedger(),
        blobs=BlobStore(out / "work" / "blobs"),
        rt=rt,
        deny=_deny(cfg, notes),
        asr=_noise(cfg, notes),
        gate_extra=_train_texts(notes),
    )


def _deny(cfg: Any, notes: list[str]) -> Any:
    from modules.datagen.pipelines.operations.run import load_denylist

    try:
        return load_denylist(cfg)
    except Exception as e:
        notes.append(f"deny list not loaded ({e}); names checked against the train catalog only")
        return None


def _noise(cfg: Any, notes: list[str]) -> dict[str, Any]:

    if not cfg.asr.noise_model:
        return {}
    from modules.datagen.pipelines.operations.run import asr_channels

    try:
        return asr_channels(cfg.model_copy(update={"asr": cfg.asr.model_copy(update={"oof_block_cache": None})}))
    except Exception as e:
        notes.append(f"noise channel not loaded ({e}): slots plan the asr track only from authored lines")
        return {}


def _issue(stage: str, where: str, code: str, message: str) -> dict:
    return {"stage": stage, "where": where, "code": code, "message": message}


def _feedback(stage: str, path: str, found: list[FeedbackIssue], prefix: str = "") -> list[dict]:

    out = []
    for i in found:
        inner = ".".join(x for x in (prefix, i.where or "") if x)
        out.append(_issue(stage, f"{path}:{inner}" if inner else path, i.code, i.message))
    return out


def _stage_of(path: str) -> str:
    return {"flows": "flows", "scenarios": "scenarios", "asr": "asr"}.get(path.split("/")[0], "apps")


def _present_stage(pack: AuthoredPack) -> str:

    paths = [*pack.digests, *(i.path for i in pack.issues)]
    present = "apps"
    for stage in STAGES[1:]:
        if any(p.split("/")[0] == stage for p in paths):
            present = stage
    return present


def _lints(stage: str, state: CheckState) -> list[dict]:
    out = []
    for lint in STAGE_LINTS.get(stage, ()):
        name = getattr(lint, "__qualname__", repr(lint))
        try:
            found = lint(state)
        except Exception as e:
            out.append(_issue(stage, "", "lint_error", f"{name}: {type(e).__name__}: {e}"))
            continue
        out += [_issue(stage, i.path, i.code, i.message) for i in found]
    return out


def _t_link_samples(state: CheckState, i: int, link: Any, entry: dict) -> list[dict]:

    from modules.datagen.sources.authored import known

    tool = known.T_TOOLS.get(link.target_tool)
    tp = tool.params.get(link.target_param) if tool is not None else None
    if tp is None:
        return []
    entry["t_kind"] = tp.kind
    out = []
    for w, values in sorted(entry["samples"].items()):
        world = state.worlds.get(int(w[1:]))
        for v in values:
            why = known.value_issue(tp.kind, v, getattr(world, "current_time", None))
            if why:
                out.append(_issue("apps", f"links.json:[{i}]", "link_t_kind", f"{link.source_tool} {link.source_path!r} gives {v!r} in {w}, which {link.target_tool}.{link.target_param} ({tp.kind}) cannot take: {why}"))
    return out


def _session(a: Authored, world: WorldSpec, catalog: dict, tools: dict) -> dict:

    from modules.datagen.sources.synthetic.apps import _history
    from modules.datagen.sources.synthetic.apps import author_notes

    ans, bp = a.answer, a.bp
    notes = author_notes(a, catalog, "", ())
    history = _history(bp, ans, [t.text_en for t in bp.history], world, "check", tools)
    return {
        "role": a.role,
        "behaviour": a.cell.behaviour,
        "cell": a.cell.key(),
        "history": [
            {"role": t["role"], "calls": [{**c, "result": r} for c, r in zip(t.get("tool_calls", ()), t.get("tool_results", ()))]}
            for t in history
        ],
        "calls": [{**c, "result": r} for c, r in zip(ans.calls, ans.results)],
        "expected_diff": ans.expected_diff,
        "final_hash": ans.final_hash,
        "ask": {"tool": bp.ask.tool, "param": bp.ask.param} if bp.ask else None,
        "withheld": list(a.withheld),
        "must_say": list(notes.must_say),
        "must_not_say": list(notes.must_not_say),
        "gold_only": list(notes.gold_only_strings),
        "values_to_keep": list(notes.must_say),
    }


def _prepare_out(out: Path, root: Path) -> None:
    out, root = out.resolve(), root.resolve()
    if out == root or out.is_relative_to(root) or root.is_relative_to(out):
        raise ValueError(f"check output {out} must lie outside the pack {root}")
    for name in OUTPUTS:
        shutil.rmtree(out / name, ignore_errors=True)
    for name in ("report.json", "links.json"):
        (out / name).unlink(missing_ok=True)
    for name in OUTPUTS:
        (out / name).mkdir(parents=True, exist_ok=True)


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=1, default=str) + "\n", encoding="utf-8")


def _stage_facts(stage: str, state: CheckState) -> dict:
    if stage == "apps":
        return {
            "roles": state.roles,
            "tools": state.kinds,
            "worlds": {f"w{w}": {"world_id": x.world_id, "current_time": x.current_time} for w, x in state.worlds.items()},
        }
    if stage == "flows":
        return {"slots": {k: {"flow": r.flow, "twin": r.twin, "sessions": len(r.authored)} for k, r in state.slots.items()}}
    if stage == "scenarios":
        facts: dict = {"slots": {k: {"cases": [c.case_id for _, _, c in r.cases]} for k, r in state.slots.items()}}
        if state.pack.family is not None and state.pack.family.wave:
            from modules.datagen.sources.authored import lints


            facts["wave_voice"] = lints.wave_voice_report(state.pack)
        return facts
    return {"slots": {k: sorted(r.report.get("asr", {})) for k, r in state.slots.items()}}


def _install_lane_lints() -> None:

    from modules.datagen.sources.authored import wiring

    wiring.install(STAGE_LINTS)


_install_lane_lints()
