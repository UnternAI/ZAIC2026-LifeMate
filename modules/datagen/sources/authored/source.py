from __future__ import annotations

import asyncio
import dataclasses
import json
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any

import modules.datagen.runtime.identity as ids
from modules.datagen.contracts.native import canonical_hash
from modules.datagen.sources.authored import distractors
from modules.datagen.sources.authored import flows as flow_lib
from modules.datagen.sources.authored import known
from modules.datagen.sources.authored import topup
from modules.datagen.sources.authored.pack import ROLES
from modules.datagen.sources.authored.pack import AuthoredPack
from modules.datagen.sources.authored.pack import PackError
from modules.datagen.sources.base import Rejection
from modules.datagen.sources.curriculum.blueprint import UNCAUSED_OK
from modules.datagen.sources.curriculum.blueprint import REFUSED_WRITES
from modules.datagen.sources.base import plan_row
from modules.datagen.sources.synthetic.apps import Authored
from modules.datagen.sources.synthetic.apps import Family
from modules.datagen.sources.synthetic.apps import FamilyPlan
from modules.datagen.sources.synthetic.apps import SynthApps
from modules.datagen.sources.synthetic.apps import _atomic_write
from modules.datagen.sources.synthetic.apps import act_twin_cell
from modules.datagen.sources.synthetic.apps import issue

if TYPE_CHECKING:
    from modules.datagen.sources.authored.lints import PublicSelectionAuthority
    from modules.datagen.contracts.episodes.gen import RequestGen
    from modules.datagen.contracts.episodes.work import CaseSpec
    from modules.datagen.pipelines.native.runner import RunCtx
    from modules.datagen.sources.asr.authored import AsrHypsGen
    from modules.datagen.sources.base import PlanRow
    from modules.datagen.sources.curriculum.blueprint import FeedbackIssue
    from modules.datagen.sources.curriculum.cells import Cell
    from modules.datagen.world.state import WorldSpec

MAX_SLOTS = 80
FLOW_TAG = "flow:"
TEXT_LANG_TAG = "text_lang:"
STYLE_TAG = "style:"
ASR_TAG = "asr:"
AUTHORED = "authored"
NOISE = "noise"
NOISE_REDRAWS = 8
REDRAW_STEP = 7919


def slot_of(source_ref: str) -> str:

    _, w, b = source_ref.split(".")
    return f"{w}.{b}"


class AuthoredFamiliesSource(SynthApps):


    def __init__(
        self,
        cfg: Any,
        pack_path: str | Path | None,
        *,
        pack: AuthoredPack | None = None,
        strict: bool = True,
        selection_authority: PublicSelectionAuthority | None = None,
    ):
        loaded = pack if pack is not None else AuthoredPack.load(pack_path, strict=strict)
        if loaded.family is None:
            raise PackError(f"{loaded.root}: the pack has no valid family.json")
        super().__init__(cfg, cards=[])
        self.pack = loaded


        self.selection_authority = selection_authority
        self.select: str | None = getattr(cfg, "c2_authored_select", None)
        self.distractors: dict[str, tuple[str, ...]] = distractors.load(
            getattr(cfg, "c2_authored_distractors", None), loaded.family.family_id
        )
        from modules.datagen.sources.curriculum.splits import read_id_list


        self._excluded_apps = frozenset(a for rel in cfg.splits.exclude_apps for a in read_id_list(rel))
        self.feedback: dict[str, list[FeedbackIssue]] = {}
        self.authored: dict[str, list[Authored]] = {}


    def identity_manifest(self) -> dict:

        out = self.pack.identity(self.select)
        try:
            slots = self.pack.slot_keys(self.select)
        except PackError:
            slots = None
        bound = distractors.digest(self.distractors, slots)
        return {**out, "distractors": bound} if bound else out

    def digest(self) -> str:
        return canonical_hash(self.identity_manifest())


    def family_plans(self, ctx: RunCtx) -> dict[str, FamilyPlan]:

        if self._plans is None:
            fam = self.pack.family
            entries = {a.role: a for a in fam.apps}
            self._plans = {
                fam.family_id: FamilyPlan(
                    family_id=fam.family_id,
                    cards=tuple(entries[r].kind for r in ROLES),
                    styles=tuple(entries[r].style for r in ROLES),
                    dev_synth=fam.dev_synth,
                )
            }
        return self._plans

    def plan(self, ctx: RunCtx, pilot: int | None) -> list[PlanRow]:

        refs = self.pack.refs(self.select)
        if len(refs) > MAX_SLOTS:
            raise PackError(f"{len(refs)} slots selected; one pack plans at most {MAX_SLOTS}")
        asr = self.pack.stage() == "asr" or "noise" in ctx.asr
        only = getattr(self.cfg, "c2_authored_tracks", None)
        if only == "asr" and not asr:
            raise PackError("c2_authored_tracks=asr needs the pack's recogniser lines or a noise channel")
        tracks = (only,) if only else ("text", "asr") if asr else ("text",)
        rows = [
            plan_row(
                ctx,
                self.kind,
                self.pack.flows[slot_of(ref)].cell.to_cell().key(),
                ref,
                tracks,
            )
            for ref in refs
        ]
        return rows if pilot is None else rows[:pilot]


    def _bind_family_scope(self, ctx: RunCtx, fp: FamilyPlan) -> None:

        try:
            refs = self.pack.refs(self.select) if self.pack.flows else []
        except PackError:
            refs = []
        if refs:
            first = ids.plan_id(ctx.recipe.digest(), self.kind, refs[0], 0)
            ctx.ledger.bind_attempt(f"{self.kind}/{fp.family_id}", first)

    def _param_fit_issues(self, spec: Any, *, main: bool) -> list[FeedbackIssue]:

        return []


    def _fit_cell(self, ctx: RunCtx, slot: PlanRow, fam: Family, cell: Cell) -> Cell:

        return cell

    def t_apps(self, key: str) -> tuple[str, ...]:

        doc = self.pack.flows.get(key)
        return known.session_apps(doc) if doc is not None and flow_lib.uses_t(doc) else ()

    def _installed(self, ctx: RunCtx, slot: PlanRow, fam: Family) -> list[str]:

        own = super()._installed(ctx, slot, fam)
        key = slot_of(slot.source_ref)
        if getattr(self.cfg, "c2_authored_distractors", None) and key not in self.distractors:
            raise distractors.DistractorError(f"{slot.source_ref}: the distractor file has no entry for this slot")
        called = self.t_apps(key)
        extra = tuple(a for a in self.distractors.get(key, ()) if a not in called)
        if not extra and not called:
            return own
        if extra:
            distractors.check(extra, ctx.rt.train_app_ids, own, slot.source_ref, excluded=self._excluded_apps)
        usable = [a for a in called if known.app_refusal(a, ctx.rt.train_app_ids, own, slot.source_ref, self._excluded_apps) is None]
        merged = [*own, *extra, *usable]
        return [merged[i] for i in ids.rng_for(slot.plan_id, "installed_all").permutation(len(merged))]

    def app_of(self, fam: Family, role: str) -> str:

        return fam.apps[ROLES.index(role)].spec.id


    def _t_issues(self, ctx: RunCtx, world: WorldSpec, installed: list[str], authored: list[Authored]) -> list[FeedbackIssue]:

        from modules.datagen.sources.synthetic.apps import _history

        tools = ctx.rt.tool_map(installed)
        own = {a for a in installed if ctx.rt.spec_of(a) is not None}
        out: list[FeedbackIssue] = []
        for a in authored:
            turns = _history(a.bp, a.answer, [t.text_en for t in a.bp.history], world, "t_check", tools)
            history = [c for t in turns for c in t.get("tool_calls", ())]
            for part, calls in (("history", history), ("calls", list(a.answer.calls))):
                for i, call in enumerate(calls):
                    name = call.get("name") or ""
                    if name.startswith("sys.") or known.t_app(name) in own:
                        continue
                    out += [issue(code, msg, f"{part}[{i}]") for code, msg in known.call_issues(name, call.get("arguments") or {}, world.current_time)]
        return out


    def _speech_seed(self, ctx: RunCtx, slot: PlanRow, a: Authored, k: int) -> int:

        from modules.datagen.sources.synthetic.apps import speech_seed

        if self.cfg.c2_authored_noise_seed_mode != "source_v1" or self.speech_choice(ctx, slot, a, k) != NOISE:
            return super()._speech_seed(ctx, slot, a, k)
        key = canonical_hash({
            "namespace": "authored-noise-source-v1",
            "source": self.identity_manifest(),
            "source_ref": slot.source_ref,
            "seed": self.cfg.run.seed,
        })
        return speech_seed(int(key[:8], 16), a.role, k, self.cfg.asr.seed_offset)


    def _case(
        self,
        ctx: RunCtx,
        slot: PlanRow,
        fam: Family,
        world: WorldSpec,
        a: Authored,
        gen: RequestGen,
        k: int,
        installed: list[str],
        pair: str | None,
    ) -> CaseSpec:
        case = super()._case(ctx, slot, fam, world, a, gen, k, installed, pair)
        case = dataclasses.replace(case, tags=case.tags | self.lane_tags(ctx, slot, a, k))
        return self._redraw_noise(ctx, slot, a, k, case)

    def _redraw_noise(self, ctx: RunCtx, slot: PlanRow, a: Authored, k: int, case: CaseSpec) -> CaseSpec:

        from modules.datagen.checks.episode.textutil import reference_year
        from modules.datagen.sources.asr.case_mix import RELEASE_AFTER
        from modules.datagen.sources.asr.case_mix import record_tags
        from modules.datagen.sources.base import case_asr_gates
        from modules.datagen.sources.base import history_texts
        from modules.datagen.sources.base import history_values_lost
        from modules.datagen.sources.base import with_speech

        if case.public.utterance.block is None or self.speech_choice(ctx, slot, a, k) != NOISE:
            return case
        channel = ctx.asr.get("noise")
        year = reference_year(case.public.context.get("current_time"))
        first = self._speech_seed(ctx, slot, a, k)
        mixed = getattr(channel, "case_mix", None) is not None
        used, release = first, False
        for j in range(1, NOISE_REDRAWS + 1):
            gates = case_asr_gates(case, "asr", ctx.blobs)


            if all(g.status != "fail" for g in gates.values()) and not history_values_lost(case.public, year, case.gold.calls):
                break
            used, release = first + REDRAW_STEP * j, mixed and j > RELEASE_AFTER
            public = with_speech(case.public, channel, used, mix_seed=first if mixed else None, mix_release=release)
            case = dataclasses.replace(case, public=public)
        if mixed:
            records = channel.records(
                case.public.utterance, history_texts(case.public), used, mix_seed=first, mix_release=release
            )
            case = dataclasses.replace(case, tags=case.tags | record_tags(records))
        return case


    def required_gates(self, case: Any, behaviour: Any) -> tuple[str, ...]:

        base = super().required_gates(case, behaviour)
        if any(t.startswith(distractors.TAG) for t in getattr(case, "tags", ())):

            base = (*base, "NO_DISTRACTOR_CALL")
        return (*base, "REVIEW") if getattr(self.cfg.roles, "reviewer", None) else base

    async def review_for(self, public: Any, track: Any, ctx: Any, accepted: Any, *, key: str) -> dict:

        role = getattr(self.cfg.roles, "reviewer", None)
        if role is None:
            return {}
        from modules.datagen.agents.native.review import GATE
        from modules.datagen.agents.native.review import review

        report = await review(
            public, track, ctx, observed=accepted.turns, provider=role.provider, effort=role.effort, key=key
        )
        return {GATE: report.result}

    def lane_tags(self, ctx: RunCtx, slot: PlanRow, a: Authored, k: int) -> frozenset[str]:

        key = slot_of(slot.source_ref)
        doc, sc = self.pack.flows.get(key), self.pack.scenarios.get(key)
        tags = {f"{ASR_TAG}{self.speech_choice(ctx, slot, a, k)}"}
        called = self.t_apps(key)
        tags |= {f"{distractors.TAG}{app}" for app in self.distractors.get(key, ()) if app not in called}
        if doc is not None:
            tags.add(f"{FLOW_TAG}{doc.flow}")
        if sc is not None:
            tags.add(f"{STYLE_TAG}{sc.style}")
        if (lang := topup.plan_text_lang(self.pack, key)) is not None and doc is not None and flow_lib.uses_t(doc):
            tags.add(f"{TEXT_LANG_TAG}{lang}")
            tags.update(f"translation:call_{i}.{n}" for i, c in enumerate(doc.blueprint.calls) for n, r in c.args.items()
                        if topup.is_translation(self.pack, key, i, n, r))
        return frozenset(tags)


    def asr_lines(
        self, slot: PlanRow, a: Authored, k: int
    ) -> tuple[AsrHypsGen, tuple[AsrHypsGen, ...]] | None:

        doc = self.pack.asr.get(slot_of(slot.source_ref))
        role = doc.hyps.get(a.role) if doc is not None else None
        if role is None or not 0 <= k < len(role.variants):
            return None
        return role.variants[k], role.history

    def draws_authored(self, ctx: RunCtx, slot: PlanRow) -> bool:

        share = self.cfg.cases.c6.authored_share
        if share is None or "noise" not in ctx.asr:
            return True
        return bool(ids.rng_for(slot.plan_id, "c6_authored").random() < share)

    def speech_choice(self, ctx: RunCtx, slot: PlanRow, a: Authored, k: int) -> str:

        has = self.asr_lines(slot, a, k) is not None
        return AUTHORED if has and self.draws_authored(ctx, slot) else NOISE

    def authored_channel(self, slot: PlanRow, a: Authored, k: int) -> Any | None:

        lines = self.asr_lines(slot, a, k)
        if lines is None:
            return None
        from modules.datagen.sources.asr.authored import AuthoredChannel

        return AuthoredChannel(lines[0], lines[1])

    def _speech_channel(self, ctx: RunCtx, slot: PlanRow, a: Authored, k: int) -> Any | None:
        if self.speech_choice(ctx, slot, a, k) == AUTHORED:
            return self.authored_channel(slot, a, k)
        return super()._speech_channel(ctx, slot, a, k)
