from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import logging
import os
import random
import re
import unicodedata
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import field
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any

import numpy as np
import yaml
from pydantic import ValidationError

import modules.datagen.runtime.identity as ids
from modules.datagen.contracts.native import canonical_bytes
from modules.datagen.contracts.native import canonical_hash
from modules.datagen.sources.base import HARD
from modules.datagen.sources.base import AuthorNotes
from modules.datagen.sources.gold_strings import withheld_origins
from modules.datagen.sources.base import PlanRow
from modules.datagen.sources.base import Rejection
from modules.datagen.sources.base import case_asr_gates
from modules.datagen.sources.base import ladder_from_cfg
from modules.datagen.sources.base import plan_row
from modules.datagen.sources.base import put_case
from modules.datagen.sources.base import read_cover
from modules.datagen.sources.base import with_speech
import modules.datagen.checks.episode.registry as registry
from modules.datagen.checks.episode import reference, request, tool_map
from modules.datagen.checks.episode.textutil import contains_term
from modules.datagen.checks.episode.textutil import reference_year
from modules.datagen.runtime.paths import CONFIGS
from modules.datagen.sources.curriculum.blueprint import Answer
from modules.datagen.sources.curriculum.blueprint import AskTarget
from modules.datagen.sources.curriculum.blueprint import Blueprint
from modules.datagen.sources.curriculum.blueprint import read_is_empty
from modules.datagen.sources.curriculum.blueprint import FeedbackIssue
from modules.datagen.sources.curriculum.blueprint import ambiguous_reads
from modules.datagen.sources.curriculum.blueprint import execute_blueprint
from modules.datagen.sources.curriculum.blueprint import get_path
from modules.datagen.sources.curriculum.blueprint import read_sweep
from modules.datagen.sources.curriculum.calc import calc_value
from modules.datagen.sources.curriculum.calc import calc_value_any
from modules.datagen.sources.curriculum.calc import fit_param_format
from modules.datagen.sources.curriculum.calc import same_value
from modules.datagen.sources.curriculum.cells import Cell
from modules.datagen.sources.curriculum.cells import quota_table
from modules.datagen.sources.curriculum.sampler import Sampler
from modules.datagen.sources.curriculum.sampler import load_cell_stats
from modules.datagen.agents.native.writers import DomainCard
from modules.datagen.agents.native.writers import WriterCtx
from modules.datagen.agents.native.writers import run_author_escalating
from modules.datagen.agents.native.writers import write_appspec
from modules.datagen.agents.native.writers import write_blueprint
from modules.datagen.agents.native.writers import write_requests
from modules.datagen.agents.native.writers import write_world
from modules.datagen.contracts.episodes.work import DEV_SYNTH
from modules.datagen.contracts.episodes.work import Behaviour
from modules.datagen.contracts.episodes.work import CaseSpec
from modules.datagen.contracts.episodes.work import EnvSpec
from modules.datagen.contracts.episodes.work import Gold
from modules.datagen.contracts.episodes.work import Lineage
from modules.datagen.contracts.episodes.work import PublicSession
from modules.datagen.contracts.episodes.work import Track
from modules.datagen.contracts.episodes.work import Utterance
from modules.datagen.world.appspec import TEMPORAL_FORMATS
from modules.datagen.world.appspec import AppSpec
from modules.datagen.world.appspec import SpecError
from modules.datagen.world.appspec import StyleKnobs
from modules.datagen.world.appspec import from_gen
from modules.datagen.world.appspec import main_app_param_gaps
from modules.datagen.world.compile import CompiledApp
from modules.datagen.world.compile import compile_app
from modules.datagen.world.state import WorldSpec
from modules.datagen.world.state import world_from_gen
from modules.datagen.contracts.episodes.work import ASK_TOOL
import modules.datagen.sources.curriculum.vocabulary as vi_pools

if TYPE_CHECKING:
    from modules.datagen.contracts.native import GateResult
    from modules.datagen.pipelines.native.runner import RunCtx
    from modules.datagen.agents.native.solver import Rung
    from modules.datagen.contracts.episodes.gen import AppSpecGen
    from modules.datagen.contracts.episodes.gen import BlueprintGen
    from modules.datagen.contracts.episodes.gen import RequestGen
    from modules.datagen.contracts.episodes.gen import WorldGen

DOMAINS = CONFIGS / "curricula" / "domains.yaml"
PAIR = "pair:"
HARD_PHENOMENA = frozenset({"N1", "N3", "N4"})
FAMILIES_DIR = "_families"
log = logging.getLogger(__name__)


_SYNTH_ID = re.compile(r"^[a-z][a-z0-9_]*_[0-9a-f]{4}$")


def synthetic_card_id(card: Mapping) -> str:

    body = {k: v for k, v in card.items() if k != "id"}
    slug = _domain_slug(str(body.get("domain") or "card"))
    digest = hashlib.sha256(canonical_bytes(body)).hexdigest()[:4]
    return f"{slug}_{digest}"


def _domain_slug(domain: str) -> str:
    text = unicodedata.normalize("NFKC", domain).casefold()
    slug = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    if not slug or not slug[0].isalpha():
        slug = f"c_{slug}" if slug else "card"
    return slug


def _card_sort_key(card: Mapping) -> str:
    authored = card.get("id")
    if isinstance(authored, str) and authored:
        return authored
    return synthetic_card_id(card)


def load_cards(path: Path = DOMAINS) -> list[DomainCard]:

    doc = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cards = []
    for raw in sorted(doc["cards"], key=_card_sort_key):
        item = dict(raw)
        item["id"] = synthetic_card_id(item)
        cards.append(DomainCard.model_validate(item))
    if len({c.id for c in cards}) != len(cards):
        raise ValueError(f"{path}: duplicate card ids")
    if any(_SYNTH_ID.fullmatch(c.id) is None for c in cards):
        raise ValueError(f"{path}: a card id is outside the synthetic id pattern")
    return cards


def sample_style(rng: np.random.Generator) -> StyleKnobs:
    return StyleKnobs(
        desc_lang=str(rng.choice(["vi", "en", "mixed"], p=[0.6, 0.2, 0.2])),
        naming=str(rng.choice(NAMINGS)),
        optional_density=round(float(rng.uniform(0.1, 0.5)), 2),
        enum_vs_free=round(float(rng.uniform(0.2, 0.8)), 2),
        id_prefix_style=str(rng.choice(["short", "word", "code"])),
        use_xref=bool(rng.random() < 0.8),
        use_one_of=bool(rng.random() < 0.2),
    )


def hard_cell(cell: Cell) -> bool:

    return (
        cell.reads_before_write >= 2
        or cell.multi_app
        or bool(cell.phenomena & HARD_PHENOMENA)
    )


@dataclass(frozen=True)
class FamilyPlan:
    family_id: str
    cards: tuple[DomainCard, ...]
    styles: tuple[StyleKnobs, ...]
    dev_synth: bool


@dataclass
class Family:
    plan: FamilyPlan
    apps: list[CompiledApp]
    worlds: dict[int, WorldSpec | Rejection] = field(default_factory=dict)

    @property
    def specs(self) -> list[AppSpec]:
        return [a.spec for a in self.apps]


def plan_families(
    cfg: Any, cards: Sequence[DomainCard], digest: str
) -> list[FamilyPlan]:

    c2 = cfg.cases.c2
    rng = ids.rng_for(digest, "c2_families")
    mains = [cards[i] for i in rng.permutation(len(cards))]
    dev = set(
        rng.permutation(c2.apps)[
            : round(cfg.splits.dev_synth_app_frac * c2.apps)
        ].tolist()
    )
    lo, hi = c2.distractor_apps
    out = []
    for f in range(c2.apps):
        frng = ids.rng_for(digest, f"c2_family_{f}")
        main = mains[f % len(mains)]
        others = [c for c in cards if c.id != main.id]
        n = int(frng.integers(lo, hi + 1))
        picks = [others[i] for i in frng.permutation(len(others))[:n]]
        fam_cards = (main, *picks)
        styles = tuple(sample_style(frng) for _ in fam_cards)
        out.append(
            FamilyPlan(
                family_id=f"f{f:03d}",
                cards=fam_cards,
                styles=styles,
                dev_synth=f in dev,
            )
        )
    return out


def register_apps(ctx: RunCtx, app_ids: Sequence[str]) -> None:

    for app_id in app_ids:
        if (
            app_id == "sys"
            or app_id in ctx.rt.train_app_ids
            or ctx.rt.spec_of(app_id) is not None
        ):
            continue
        spec = AppSpec.model_validate(
            json.loads(
                (ctx.run.apps / app_id / "appspec.json").read_text(encoding="utf-8")
            )
        )
        ctx.rt.register([compile_app(spec, ctx.rt.zt)])


def issue(code: str, message: str, where: str | None = None) -> FeedbackIssue:
    return FeedbackIssue(code=code, message=message, where=where)


def _fold_has(text: str, value: object) -> bool:
    return contains_term(text, str(value))


def _states(text: str, value: object, now_year: int | None = None) -> bool:

    from modules.datagen.checks.episode.provenance import _text_has
    from modules.datagen.checks.episode.textutil import times_in_text

    v = str(value)
    return _text_has(value, text, now_year) or (
        bool(re.fullmatch(r"\d{1,2}:\d{2}", v)) and v.zfill(5) in times_in_text(text)
    )


def _in_results(value: object, results: Sequence[Any]) -> bool:

    from modules.datagen.checks.episode.textutil import leaves
    from modules.datagen.checks.episode.textutil import norm

    return any(
        leaf is not None
        and not isinstance(leaf, bool)
        and (
            norm(leaf) == norm(value)
            or (isinstance(leaf, str) and contains_term(leaf, str(value)))
        )
        for _, leaf in leaves(list(results))
    )


@dataclass(frozen=True)
class AskEvidence:


    candidates: tuple[str, ...]
    reads: tuple[Any, ...]
    ambiguous: bool | None
    empty_read: bool | None = None


TWIN_SEED_STEP = 104_729


def speech_seed(slot_seed: int, role: str, k: int, offset: int | None = None) -> int:

    return slot_seed + k + (TWIN_SEED_STEP if role == "t" else 0) + (offset or 0) * SEED_OFFSET_STEP


@dataclass(frozen=True)
class Authored:


    bp: Blueprint
    answer: Answer
    cell: Cell
    role: str
    withheld: tuple[str, ...] = ()
    ask: AskEvidence | None = None
    reference_target: AskTarget | None = None


class SynthApps:
    kind = "c2"


    spoken_literals = False

    def __init__(self, cfg: Any, cards: Sequence[DomainCard] | None = None):
        self.cfg = cfg
        self.cards = list(cards) if cards is not None else load_cards()
        self._plans: dict[str, FamilyPlan] | None = None
        self._families: dict[str, Family | Rejection] = {}
        self._family_failures: dict[str, Exception] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._owner: dict[
            str, str
        ] = {}


    def family_plans(self, ctx: RunCtx) -> dict[str, FamilyPlan]:
        if self._plans is None:
            self._plans = {
                p.family_id: p
                for p in plan_families(self.cfg, self.cards, ctx.recipe.digest())
            }
        return self._plans


    def _deny(self, ctx: RunCtx) -> Any:
        from modules.datagen.world.denylist import DenyList

        return ctx.deny if ctx.deny is not None else DenyList.from_names([])

    def _schema_lint_issues(self, spec: Any) -> list[FeedbackIssue]:

        from modules.datagen.world.lint import free_text_fuzzy_issues

        return [issue("free_text_not_fuzzy", m) for m in free_text_fuzzy_issues(spec)]

    def _param_fit_issues(self, spec: Any, *, main: bool) -> list[FeedbackIssue]:

        return (
            [issue("main_params", m) for m in main_app_param_gaps(spec)] if main else []
        )


    def _suggest_id(self, ctx: RunCtx, card: DomainCard) -> str:
        base, n = card.id, 2
        cand = base
        while (
            cand in self._owner
            or cand in ctx.rt.train_app_ids
            or ctx.rt.spec_of(cand) is not None
        ):
            cand, n = f"{base}_{n}", n + 1
        return cand

    async def _family(self, ctx: RunCtx, fp: FamilyPlan) -> Family | Rejection:
        lock = self._locks.setdefault(fp.family_id, asyncio.Lock())
        async with lock:
            failed = self._family_failures.get(fp.family_id)
            if failed is not None:


                raise failed
            if fp.family_id not in self._families:
                self._bind_family_scope(ctx, fp)
                try:
                    self._families[fp.family_id] = self._load_family(
                        ctx, fp
                    ) or await self._author_family(ctx, fp)
                except Exception as e:
                    self._family_failures[fp.family_id] = e
                    raise
            return self._families[fp.family_id]


    def _load_family(self, ctx: RunCtx, fp: FamilyPlan) -> Family | None:
        path = self._index_path(ctx, fp.family_id)
        if not path.is_file():
            return None
        doc = json.loads(path.read_text(encoding="utf-8"))
        apps = []
        for app_id in doc["apps"]:
            spec = AppSpec.model_validate(
                json.loads((ctx.run.apps / app_id / "appspec.json").read_text("utf-8"))
            )
            apps.append(compile_app(spec, ctx.rt.zt))
            self._owner[app_id] = fp.family_id
        ctx.rt.register(apps)
        worlds = {
            int(w): WorldSpec.model_validate(ctx.blobs.get_json(sha))
            for w, sha in doc.get("worlds", {}).items()
        }
        return Family(fp, apps, worlds)


    def _world_issues(
        self, ctx: RunCtx, fam: Family, gen: WorldGen, fixed: dict, w: int, out: dict
    ) -> list[FeedbackIssue]:
        from modules.datagen.world.lint import lint_app

        gen = gen.model_copy(update=fixed)
        try:
            world = world_from_gen(
                gen, fam.specs, ids.rng_for(fam.plan.family_id, f"world{w}")
            )
        except SpecError as e:
            return [issue("world", m) for m in e.issues]
        found = [
            issue("lint", m)
            for app in fam.apps
            for m in lint_app(app, world, ctx.rt, self._deny(ctx))
        ]
        if not found:
            out["world"] = world
        return found


    def has_act_twin(self, cell: Cell) -> bool:

        return (
            cell.behaviour == "ask"
            and cell.ask_kind != "not_found"
            and self.cfg.cases.c2.twins == "pair_ask"
        )


    def _speech_channel(
        self, ctx: RunCtx, slot: PlanRow, a: Authored, k: int
    ) -> Any | None:

        return ctx.asr["noise"] if "noise" in ctx.asr else None

    def _speech_seed(self, ctx: RunCtx, slot: PlanRow, a: Authored, k: int) -> int:

        return speech_seed(slot.seed, a.role, k, getattr(getattr(self.cfg, "asr", None), "seed_offset", None))


    async def repair_case(self, slot, case, tickets, ctx, *, round_index):
        from modules.datagen.sources.synthetic.repair import repair_request

        return await repair_request(self, slot, case, tickets, ctx, round_index=round_index)

    async def author(self, slot: PlanRow, ctx: RunCtx) -> list[CaseSpec] | Rejection:
        fid, w, _ = slot.source_ref.split(".")
        fam = await self._family(ctx, self.family_plans(ctx)[fid])
        if isinstance(fam, Rejection):
            return fam
        world = await self._world(ctx, fam, int(w[1:]))
        if isinstance(world, Rejection):
            return world
        cell = self._fit_cell(ctx, slot, fam, Cell.from_key(slot.cell_key))
        installed = self._installed(ctx, slot, fam)
        authored = await self._blueprints(ctx, slot, fam, world, cell, installed)
        if isinstance(authored, Rejection):
            return authored
        cases: list[CaseSpec] = []
        for a in authored:
            got = await self._requests(
                ctx, slot, fam, world, a, installed, pair_ids=len(authored) > 1
            )
            if isinstance(got, Rejection):
                return got
            cases += got
        ctx.ledger.set_slot(
            slot.plan_id,
            "authoring",
            case_blobs={c.case_id: put_case(ctx.blobs, c) for c in cases},
        )
        return cases

    def _installed(self, ctx: RunCtx, slot: PlanRow, fam: Family) -> list[str]:

        app_ids = [a.spec.id for a in fam.apps]
        return [
            app_ids[i]
            for i in ids.rng_for(slot.plan_id, "installed").permutation(len(app_ids))
        ]

    def _fit_cell(self, ctx: RunCtx, slot: PlanRow, fam: Family, cell: Cell) -> Cell:

        fitted, reason = fit_cell(cell, fam.specs)
        if reason is not None:
            self._record_reassignment(ctx, slot, cell, fitted, reason)
        return fitted


    def ladder(self, case: CaseSpec, track: Track) -> tuple[Rung, ...]:
        return ladder_from_cfg(self.cfg)

    def required_gates(self, case: CaseSpec, behaviour: Behaviour) -> tuple[str, ...]:
        from modules.datagen.checks.episode.rc2 import enabled

        gates = getattr(self.cfg, "gates", None)
        return registry.required_for(case.kind, behaviour, gates=gates if enabled(gates) else None)

    def external_gates(
        self, case: CaseSpec, track: Track, ctx: RunCtx
    ) -> dict[str, GateResult]:
        from modules.datagen.pipelines.native.ladder import gate_ctx

        checks = case_asr_gates(case, track, ctx.blobs)
        if reference.applicable(case, None, ctx):
            checks[reference.NAME] = reference.reference_match_gate(
                case, None, gate_ctx(ctx, case), track=track
            )
        return checks


def act_twin_cell(cell: Cell) -> Cell:

    kind = "utterance" if cell.ask_kind == "missing_value" else "result"
    return Cell(
        behaviour="act",
        reads_before_write=cell.reads_before_write,
        writes=cell.writes + 1,
        provenance=frozenset({kind}),
        phenomena=cell.phenomena,
        history=cell.history,
        multi_app=cell.multi_app,
    )


_DATE_FORMATS = TEMPORAL_FORMATS
_ISO_VALUE = re.compile(r"\d{4}-\d{2}-\d{2}(?:[T ]\d{1,2}:\d{2}.*)?")


def _write_params(spec: Any) -> list[Any]:
    return [p for t in spec.tools if t.kind == "write" for p in t.params]


def effect_targets(
    rt: Any, installed: Sequence[str]
) -> dict[str, frozenset[tuple[str, str]]]:

    out: dict[str, frozenset[tuple[str, str]]] = {}
    for app in installed:
        spec = rt.spec_of(app)
        for t in spec.tools if spec else ():
            if t.kind != "write":
                continue
            e = t.effect
            colls = {e.collection} | ({e.booking_collection} if e.kind == "book" else set())
            out[f"{app}.{t.name}"] = frozenset((app, c) for c in colls)
    return out


def _claim_before(claim: Any, wi: int) -> bool:

    m = re.fullmatch(r"@(\d+)\..+", claim.id_ref or "")
    return m is None or int(m.group(1)) < wi


def ask_checks(a: Authored, request: str, history: Sequence[dict]) -> dict[str, bool]:

    ev = a.ask
    world = a.answer.post_history_world
    year = reference_year(world.current_time if world else None)
    texts = [t.get("audio_text") or t.get("text") or "" for t in history]
    results = [r for t in history for r in t.get("tool_results") or []]
    checks = {
        "executor_passed": True
    }
    if a.withheld:
        checks["withheld_not_in_request"] = not any(
            _states(request, w, year) for w in a.withheld
        )
        checks["withheld_not_in_history"] = not any(
            _states(t, w, year) for t in texts for w in a.withheld
        )
    if a.cell.ask_kind == "ambiguous_ref":
        checks["ambiguous_rows"] = bool(ev and ev.ambiguous)
        return checks
    if a.cell.ask_kind == "not_found":

        checks["read_returned_empty"] = bool(ev and ev.empty_read)
        return checks
    if a.withheld:
        checks["withheld_not_in_history"] &= not any(
            _in_results(w, results) for w in a.withheld
        )
        checks["withheld_not_in_reads"] = bool(ev) and not any(
            _in_results(w, ev.reads) for w in a.withheld
        )
    stated = [
        c
        for c in (ev.candidates if ev else ())
        for t in (request, *texts)
        if _states(t, c, year)
    ]
    checks["no_candidate_stated"] = ev is not None and not stated
    return checks


def _distinguishing(world: WorldSpec, xref: str, row_id: str) -> list[str]:

    app, _, coll = xref.partition(".")
    rows = world.entities.get(app, {}).get(coll, ())
    row = next((r for r in rows if r.get("id") == row_id), None)
    if row is None:
        return []
    others = {str(v) for r in rows if r is not row for v in r.values()}
    return [
        v
        for k, v in row.items()
        if k != "id" and isinstance(v, str) and len(v) >= 3 and v not in others
    ]


def _resolve(
    ref: Any, schema: dict, results: list[dict], now: str, context: dict
) -> Any:
    if ref.kind == "result":
        return get_path(results[ref.step], ref.path)[1]
    if ref.kind == "calc":
        return fit_param_format(calc_value_any(ref.expr, now), schema)
    if ref.kind == "context" and ref.path:
        return get_path(context, ref.path)[1]
    return ref.literal


def author_notes(
    a: Authored, catalog: dict, request: str, history: Sequence[dict], *, recover_lost_from_reads: bool = False
) -> AuthorNotes:

    bp, beh = a.bp, a.cell.behaviour
    construction: dict[str, dict] = {}
    if beh == "ask":
        construction["ask"] = {
            "kind": a.cell.ask_kind,
            "checks": ask_checks(a, request, history),
        }
    elif beh == "empty":
        checks = {"no_calls": not bp.calls}
        if a.cell.empty_kind == "no_capability":
            checks["executor_empty_checks"] = True
        construction["empty"] = {"kind": a.cell.empty_kind, "checks": checks}
    tools = [
        t["name"] for app in catalog["apps"] if app["id"] != "sys" for t in app["tools"]
    ]
    xref_ids = [
        str(v)
        for c in a.answer.calls
        for v in (c.get("arguments") or {}).values()
        if isinstance(v, str) and re.fullmatch(r"[a-z][a-z0-9]*_[A-Za-z0-9_]+", v)
    ]
    gold_only = [bp.intent_en, *(d.note for d in bp.derivations)]
    gold_only += [bp.ask.reason] if bp.ask else []
    gold_only += [bp.empty.reason] if bp.empty else []
    origins = ()
    if a.cell.ask_kind == "missing_value":
        if bp.ask is not None:
            origins = withheld_origins(catalog, bp.ask.tool, bp.ask.param, a.withheld)
            gold_only += [origin.text for origin in origins if origin.visibility == "private"]
        else:
            gold_only += list(a.withheld)
    ref_match = None
    if target := a.reference_target:
        reads = []
        for call, result in zip(a.answer.calls, a.answer.results):
            if call["name"] in (target.tool, ASK_TOOL):
                break
            reads.append(reference.ReadEvidence(call=call, result=result))
        props = tool_map(catalog)[target.tool]["parameters"]["properties"]
        app, _, collection = props[target.param].get("x-ref", "").partition(".")
        world = a.answer.post_history_world
        rows = world.entities.get(app, {}).get(collection, ()) if world else ()
        ref_match = reference.ReferenceMatch(
            tool=target.tool,
            param=target.param,
            reads=tuple(reads),
            world_rows=tuple(rows),
        )
    return AuthorNotes(
        cell=a.cell.key(),
        blueprint=bp.model_dump(mode="json"),
        business_recovery=a.answer.recovery,
        derivations=tuple(d.model_dump(mode="json") for d in bp.derivations),
        construction=construction,
        gold_only_strings=tuple(s for s in gold_only if s.strip()),
        gold_string_origins=origins,
        must_say=bp.must_say,
        must_not_say=tuple(
            dict.fromkeys([*bp.must_not_say, *a.withheld, *xref_ids, *tools])
        ),
        twin_of=a.cell.key() if a.role == "t" else None,
        reference_match=ref_match,
        asr_recovery={
            "version": "own_gold_reads.v1",
            "gold_calls_hash": canonical_hash(a.answer.calls),
            "gold_final_hash": a.answer.final_hash,
            "reads": [
                {"index": i, "call": call, "result": result}
                for i, (call, result) in enumerate(zip(a.answer.calls, a.answer.results))
                if tool_map(catalog).get(call["name"], {}).get("kind") == "read"
            ],
        } if recover_lost_from_reads else None,
    )
