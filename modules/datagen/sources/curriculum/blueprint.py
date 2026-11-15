from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import Any
from typing import Literal
from contextvars import ContextVar
from typing import Sequence

from pydantic import JsonValue
from pydantic import Field
from pydantic import SerializerFunctionWrapHandler
from pydantic import model_serializer
from pydantic.json_schema import SkipJsonSchema

from modules.datagen.contracts.native import Contract
from modules.datagen.contracts.native import canonical_bytes
from modules.datagen.sources.curriculum.calc import calc_value
from modules.datagen.sources.curriculum.calc import fit_param_format
from modules.datagen.sources.curriculum.calc import same_value
from modules.datagen.contracts.episodes.gen import BlueprintGen
from modules.datagen.contracts.episodes.recovery import CounterRecovery
from modules.datagen.contracts.episodes.gen import PublicRowSelectionGen
from modules.datagen.contracts.episodes.work import ASK_TOOL
from modules.datagen.contracts.episodes.work import Behaviour
from modules.datagen.world.scored_hash import changed_state_key
from modules.datagen.world.state import WorldSpec

if TYPE_CHECKING:
    from modules.datagen.sources.curriculum.cells import Cell
    from modules.datagen.runtime.environments.catalog import CatalogRuntime as Runtime


class FeedbackIssue(Contract):


    code: str
    message: str
    where: str | None = None


class ValueRef(Contract):
    kind: str
    step: int | None = None
    path: str | None = None
    expr: str | None = None
    literal: JsonValue | None = None
    translated_from: SkipJsonSchema[str | None] = None

    public_selection: PublicRowSelectionGen | None = None


class PlannedCall(Contract):
    tool: str
    args: dict[str, ValueRef]


class HistoryTurn(Contract):
    role: Literal["user", "assistant"]
    text_en: str
    tool_calls: tuple[PlannedCall, ...] = ()


class AskTarget(Contract):
    tool: str
    param: str
    reason: str


class EmptyReason(Contract):
    kind: Literal["no_capability", "out_of_scope"]
    reason: str


class EffectClaim(Contract):
    app: str
    collection: str
    change: Literal["created", "patched", "deleted", "counter"]
    id_ref: str | None = None
    fields: dict[str, JsonValue] = {}


class Derivation(Contract):
    kind: Literal["datetime", "number"]
    expr: str
    result: str
    note: str


class Blueprint(Contract):
    intent_en: str
    history: tuple[HistoryTurn, ...]
    calls: tuple[PlannedCall, ...]
    ask: AskTarget | None
    empty: EmptyReason | None
    expected_effect: tuple[EffectClaim, ...]
    must_say: tuple[str, ...]
    must_not_say: tuple[str, ...]
    derivations: tuple[Derivation, ...]
    phenomena: tuple[str, ...]
    cell_key: str
    recovery: CounterRecovery | None = Field(default=None, exclude_if=lambda value: value is None)

    @classmethod
    def from_gen(cls, gen: BlueprintGen, cell_key: str) -> Blueprint:
        return cls.model_validate(
            {**gen.model_dump(mode="python"), "cell_key": cell_key}
        )


@dataclass(frozen=True)
class Answer:


    calls: tuple[dict, ...]
    results: tuple[dict, ...]
    final_hash: str
    behaviour: Behaviour
    expected_diff: dict
    provenance: dict[str, str]
    history_results: tuple[dict, ...]
    post_history_world: WorldSpec | None = None
    recovery: CounterRecovery | None = None


def read_is_empty(res: Any) -> bool:

    if not isinstance(res, dict) or res.get("ok") is False:
        return False
    if res.get("done") is False:
        return True
    lists = [v for v in res.values() if isinstance(v, list)]
    return bool(lists) and not any(lists)


def get_path(obj: Any, path: str) -> tuple[bool, Any]:

    for tok in re.findall(r"[^.\[\]]+", path):
        if (
            isinstance(obj, list)
            and tok.lstrip("-").isdigit()
            and -len(obj) <= int(tok) < len(obj)
        ):
            obj = obj[int(tok)]
        elif isinstance(obj, dict) and tok in obj:
            obj = obj[tok]
        else:
            return False, None
    return True, obj


def _visible_ids(obj: Any) -> set[str]:
    out: set[str] = set()
    if isinstance(obj, dict):
        if isinstance(obj.get("id"), str):
            out.add(obj["id"])
        for v in obj.values():
            out |= _visible_ids(v)
    elif isinstance(obj, list):
        for v in obj:
            out |= _visible_ids(v)
    return out


def _leaves(obj: Any) -> list[Any]:
    if isinstance(obj, dict):
        return [x for v in obj.values() for x in _leaves(v)]
    if isinstance(obj, list):
        return [x for v in obj for x in _leaves(v)]
    return [obj]


def _veq(a: Any, b: Any) -> bool:
    return a == b or (
        isinstance(a, (str, int, float))
        and isinstance(b, (str, int, float))
        and same_value(a, b)
    )


def _rows(state: dict) -> dict[str, dict[str, dict[str, dict]]]:

    return {
        app: {
            c: {
                (r.get("id") if isinstance(r, dict) and "id" in r else f"#{i}"): r
                for i, r in enumerate(rows if isinstance(rows, list) else [rows])
            }
            for c, rows in coll.items()
        }
        for app, coll in state.items()
    }


UNCAUSED_OK: ContextVar[frozenset[int]] = ContextVar("uncaused_ok", default=frozenset())
REFUSED_WRITES: ContextVar[frozenset[int]] = ContextVar("refused_writes", default=frozenset())


class _Executor:
    spoken = False

    def __init__(
        self,
        rt: Runtime,
        world: WorldSpec,
        installed: Sequence[str],
        bp: Blueprint,
        cell: Cell,
    ):
        self.rt, self.world, self.installed, self.bp, self.cell = (
            rt,
            world,
            list(installed),
            bp,
            cell,
        )
        self.tools = rt.tool_map(self.installed)
        self.issues: list[FeedbackIssue] = []
        self.env = rt.synth_env("blueprint", world, self.installed)
        self.now = world.current_time

        self.spoken = bool(getattr(rt, "temporal_spoken", False))
        self._history_log: list[dict] = []
        self._recovery_steps: list[dict] = []

    def issue(self, code: str, message: str, where: str | None = None) -> None:
        self.issues.append(FeedbackIssue(code=code, message=message, where=where))

    def kind_of(self, tool: str) -> str | None:
        return self.tools.get(tool, {}).get("kind")


    def _check_recovery(self) -> None:
        from modules.datagen.world.counter_recovery import validate_counter_recovery

        c = self.bp.recovery
        try:
            if self.bp.history or self.bp.ask or self.bp.empty or self.cell.behaviour != "act":
                raise ValueError("recovery supports a history-free act only")
            if self.installed != [c.tool.partition(".")[0]]:
                raise ValueError("recovery supports one installed synthetic app")
            spec = self.rt.spec_of(self.installed[0])
            if spec is None:
                raise ValueError("recovery requires a registered synthetic spec")

            if self.bp.must_say.count(c.authorization_clause) != 1:
                raise ValueError("missing exact user authorization in must_say")
            validate_counter_recovery(spec, self.world, c, self._recovery_steps, c.authorization_clause)
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            self.issue("recovery_invalid", str(e), "recovery")
            return

        self.issues = [i for i in self.issues if not
                       (i.code == "noop_write" and i.where == f"calls[{c.failed_call_index}]")]

    def _shape(self) -> None:

        bp, cell = self.bp, self.cell
        kinds = [self.kind_of(c.tool) for c in bp.calls]
        for c, k in zip(bp.calls, kinds):
            if k is None or c.tool.startswith("sys."):
                self.issue(
                    "unknown_tool", f"tool {c.tool!r} is not an installed tool", c.tool
                )
        writes = [i for i, k in enumerate(kinds) if k == "write"]
        b = cell.behaviour
        want = {
            "act": bool(bp.calls) and bp.ask is None and bp.empty is None,
            "read_only": bool(bp.calls)
            and bp.ask is None
            and bp.empty is None
            and not writes,
            "ask": bp.ask is not None
            and bp.empty is None
            and len(writes) == cell.writes,
            "empty": bp.empty is not None and bp.ask is None and not bp.calls,
        }[b]
        if not want:
            self.issue(
                "skeleton_mismatch", f"blueprint does not describe a {b!r} session"
            )
        if b == "act":
            if len(writes) != cell.writes:
                self.issue(
                    "skeleton_mismatch",
                    f"{len(writes)} writes, cell wants {cell.writes}",
                )
            first = writes[0] if writes else len(kinds)
            if first != cell.reads_before_write:
                self.issue(
                    "skeleton_mismatch",
                    f"{first} reads before the first write, cell wants {cell.reads_before_write}",
                )
        elif b == "ask" and cell.writes:
            if len(writes) != cell.writes:
                self.issue(
                    "skeleton_mismatch",
                    f"{len(writes)} writes before the ask, cell wants {cell.writes}",
                )
            first = writes[0] if writes else len(kinds)
            if first != cell.reads_before_write:
                self.issue(
                    "skeleton_mismatch",
                    f"{first} reads before the first write, cell wants {cell.reads_before_write}",
                )
        elif b == "ask" and len(bp.calls) != cell.reads_before_write:
            self.issue(
                "skeleton_mismatch",
                f"{len(bp.calls)} reads before the ask, cell wants {cell.reads_before_write}",
            )
        elif (
            b == "read_only"
            and cell.reads_before_write
            and len(bp.calls) != cell.reads_before_write
        ):
            self.issue(
                "skeleton_mismatch",
                f"{len(bp.calls)} reads, cell wants {cell.reads_before_write}",
            )

    def _history(self) -> list[dict]:
        calls = [c for t in self.bp.history for c in t.tool_calls]
        _, results, _ = self._main_calls(calls, "history", record_provenance=False)
        return results


    def _main_calls(
        self, planned: Sequence[PlannedCall], label: str, record_provenance: bool = True
    ) -> tuple[list[dict], list[dict], dict[str, str]]:
        calls: list[dict] = []
        results: list[dict] = []
        provenance: dict[str, str] = {}
        seen: set[bytes] = set()
        used: set[int] = set()
        for i, pc in enumerate(planned):
            where = f"{label}[{i}]"
            args = self._resolve_args(pc, i, results, where, used)
            call = {"name": pc.tool, "arguments": args}
            v = self.env.validate(pc.tool, args)
            if not v["ok"]:
                self.issue("call_invalid", f"{pc.tool}: {v['error']}", where)
                results.append({"ok": False, "error": v["error"]})
                calls.append(call)
                continue
            before = changed_state_key(self.env)
            recovery_before = (self.env.get_state(), self.env.get_state_hash()) if self.bp.recovery and label == "calls" else None

            expected_refusal = label == "calls" and i in REFUSED_WRITES.get()
            guard_refusal = self._guard_will_refuse(pc.tool, args) if expected_refusal else False
            res = self.env.call(pc.tool, args)
            if expected_refusal and not (guard_refusal and res.get("ok") is True and res.get("done") is False and changed_state_key(self.env) == before):
                self.issue("refusal_not_proven", "expected unchanged-state balance/capacity/bounds refusal was not observed", where)
            if recovery_before is not None:
                self._recovery_steps.append({"call": call, "validation": v, "result": res,
                    "before_state": recovery_before[0], "before_hash": recovery_before[1],
                    "after_state": self.env.get_state(), "after_hash": self.env.get_state_hash()})
            calls.append(call)
            results.append(res)
            self._after_call(pc, call, res, before, where, seen,
                             allow_refusal=expected_refusal and guard_refusal)
            if record_provenance and self.kind_of(pc.tool) == "write":
                provenance.update({f"call_{i}.{a}": r.kind for a, r in pc.args.items()})
            self._xref(pc, args, results[:i], where)
        if label == "calls" and self.cell.behaviour == "act":
            for i, pc in enumerate(planned):
                if self.kind_of(pc.tool) == "read" and i not in used and i not in UNCAUSED_OK.get():
                    self.issue(
                        "uncaused_read",
                        f"the read {pc.tool} is never used by a later call",
                        f"{label}[{i}]",
                    )
        return calls, results, provenance

    def _after_call(
        self,
        pc: PlannedCall,
        call: dict,
        res: dict,
        before: str,
        where: str,
        seen: set[bytes],
        *, allow_refusal: bool = False,
    ) -> None:
        kind = self.kind_of(pc.tool)
        final_read = self.cell.ask_kind == "not_found" and where == (
            f"calls[{len(self.bp.calls) - 1}]"
        )
        if kind == "read" and res.get("done") is False and not final_read:
            self.issue(
                "read_noop", f"{pc.tool} found nothing: {res.get('message')}", where
            )
        if kind == "write":
            key = canonical_bytes(call)
            if key in seen:
                self.issue(
                    "duplicate_write",
                    f"{pc.tool} repeated with identical arguments",
                    where,
                )
            seen.add(key)
            if (res.get("done") is False or changed_state_key(self.env) == before) and not (
                allow_refusal and res.get("ok") is True and res.get("done") is False
                and changed_state_key(self.env) == before
            ):
                self.issue(
                    "noop_write",
                    f"{pc.tool} changed no state: {res.get('message', 'hash unchanged')}",
                    where,
                )

    def _guard_will_refuse(self, name: str, args: dict) -> bool:

        app, _, tool_name = name.partition(".")
        spec = self.rt.spec_of(app)
        tool = next((t for t in spec.tools if t.name == tool_name), None) if spec else None
        e = tool.effect if tool else None
        if e is None:
            return False
        state = self.env.get_state().get(app, {})


        for param in tool.params:
            if param.x_ref_collection and args.get(param.name) is not None:
                if not any(row.get("id") == args[param.name]
                           for row in state.get(param.x_ref_collection, ())):
                    return False
        if e.kind == "patch_all" and e.payment:
            g = e.payment
            state = self.env.get_state().get(app, {})
            from modules.datagen.world.compile import _args, patch_all_selection

            matched, _ = patch_all_selection(e, state.get(e.collection, []), _args(tool, args), self.now)
            account = next((r for r in state.get(g.collection, ()) if r.get("id") == args.get(g.id_param)), None)
            balance, amount = account.get(g.balance_field) if account else None, args.get(g.amount_param)
            return bool(matched) and all(not isinstance(v, bool) and isinstance(v, (int,float)) for v in (balance, amount)) and amount > 0 and balance < amount
        if e.kind not in ("counter", "book"):
            return False
        row = next((r for r in self.env.get_state().get(app, {}).get(e.collection, ())
                    if r.get("id") == args.get(e.id_param)), None)
        if row is None:
            return False
        if e.kind == "book":
            value = row.get(e.capacity_field)
            return not isinstance(value, bool) and isinstance(value, (int, float)) and value <= 0
        value, delta = row.get(e.counter_field, 0), args.get(e.delta_param)
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in (value, delta)):
            return False
        return value + delta < e.bounds[0] or value + delta > e.bounds[1]

    def _resolve_args(
        self, pc: PlannedCall, idx: int, results: list[dict], where: str, used: set[int]
    ) -> dict:
        params = self.tools.get(pc.tool, {}).get("parameters", {}).get("properties", {})
        out: dict = {}
        for name, ref in pc.args.items():
            if self.tools.get(pc.tool) and name not in params:
                self.issue(
                    "unknown_param",
                    f"{pc.tool} has no parameter {name!r}",
                    f"{where}.{name}",
                )
                continue
            if ref.step is not None:
                used.add(ref.step)
            ok, value = self._resolve(
                ref, params.get(name, {}), idx, results, f"{where}.{name}"
            )
            if ok:
                if pc.tool == "email.create_draft" and name == "to" and ref.kind == "result" and isinstance(value, str):
                    value = [value]
                out[name] = value
        return out

    def _resolve(
        self, ref: ValueRef, schema: dict, idx: int, results: list[dict], where: str
    ) -> tuple[bool, Any]:
        k = ref.kind
        if k in ("utterance", "free_text", "enum", "history") and ref.literal is None:
            self.issue("missing_literal", f"a {k} value needs a literal", where)
            return False, None
        if k == "utterance":
            lit = _fold(ref.literal)
            if not any(
                lit in _fold(m) or _fold(m) in lit for m in self.bp.must_say if _fold(m)
            ):
                self.issue(
                    "utterance_not_in_must_say",
                    f"{ref.literal!r} is not covered by must_say",
                    where,
                )
            return True, ref.literal
        if k == "free_text":
            return True, ref.literal
        if k == "enum":
            if schema.get("enum") and ref.literal not in schema["enum"]:
                self.issue(
                    "enum_invalid", f"{ref.literal!r} is not in {schema['enum']}", where
                )
            return True, ref.literal
        if k == "history":
            evidence = _fold(
                json.dumps(
                    [t.model_dump(mode="json") for t in self.bp.history],
                    ensure_ascii=False,
                )
            )
            if _fold(ref.literal) not in evidence:
                self.issue(
                    "history_value_missing",
                    f"{ref.literal!r} does not occur in the history",
                    where,
                )
            return True, ref.literal
        if k == "context":
            return self._context(ref, where)
        if k == "result":
            return self._result(ref, idx, results, where)
        if k == "calc":
            return self._calc(ref, schema, where)
        self.issue("value_kind_unknown", f"unknown ValueRef kind {k!r}", where)
        return False, None

    def _context(self, ref: ValueRef, where: str) -> tuple[bool, Any]:
        if ref.path:
            ok, v = get_path(self.world.context, ref.path)
            if not ok or (ref.literal is not None and not _veq(v, ref.literal)):
                self.issue(
                    "context_value_missing",
                    f"context path {ref.path!r} does not give {ref.literal!r}",
                    where,
                )
                return False, None
            return True, v
        if ref.literal is None or not any(
            _veq(x, ref.literal) for x in _leaves(self.world.context)
        ):
            self.issue(
                "context_value_missing",
                f"{ref.literal!r} is not a context value",
                where,
            )
            return False, None
        return True, ref.literal

    def _result(
        self, ref: ValueRef, idx: int, results: list[dict], where: str
    ) -> tuple[bool, Any]:
        if (
            ref.step is None
            or not 0 <= ref.step < min(idx, len(results))
            or not ref.path
        ):
            self.issue(
                "result_step_invalid",
                f"result ref needs an earlier step and a path (step={ref.step}, path={ref.path!r})",
                where,
            )
            return False, None
        ok, v = get_path(results[ref.step], ref.path)
        if not ok:
            self.issue(
                "result_path_missing",
                f"path {ref.path!r} not in the result of step {ref.step}",
                where,
            )
            return False, None
        if ref.literal is not None and not _veq(v, ref.literal):
            self.issue(
                "result_path_mismatch",
                f"path {ref.path!r} gives {v!r}, not {ref.literal!r}",
                where,
            )
        return True, v

    def _calc(self, ref: ValueRef, schema: dict, where: str) -> tuple[bool, Any]:
        if not ref.expr:
            self.issue("calc_unparsable", "a calc value needs an expr", where)
            return False, None
        v = calc_value(ref.expr, self.now, spoken=self.spoken)
        if v is None:
            self.issue("calc_unparsable", f"cannot evaluate {ref.expr!r}", where)
            return False, None
        if ref.literal is not None and not same_value(v, ref.literal):
            self.issue(
                "calc_mismatch", f"{ref.expr!r} = {v!r}, not {ref.literal!r}", where
            )
        return True, fit_param_format(v, schema)

    def _xref(
        self, pc: PlannedCall, args: dict, earlier: list[dict], where: str
    ) -> None:

        props = self.tools[pc.tool]["parameters"]["properties"]
        for name, value in args.items():
            ref = props.get(name, {}).get("x-ref")
            if not ref:
                continue
            app = ref.partition(".")[0]
            visible: set[str] = set()
            for prev in (*self._history_log, *earlier):
                visible |= _visible_ids(prev)
            if value not in visible:
                self.issue(
                    "xref_not_visible",
                    f"{name}={value!r} ({ref}) was not returned by an earlier {app} result",
                    f"{where}.{name}",
                )


    def _ask(self, results: list[dict]) -> None:
        bp, cell = self.bp, self.cell
        a = bp.ask
        spec = self.tools.get(a.tool)
        if spec is None or a.tool.startswith("sys."):
            self.issue(
                "ask_invalid", f"ask tool {a.tool!r} is not an installed tool", "ask"
            )
            return
        params = spec["parameters"]
        if a.param not in params["properties"] or not (
            a.param in params["required"]
            or any(a.param in g for g in params.get("x-one-of", []))
        ):
            self.issue(
                "ask_invalid",
                f"{a.param!r} is not a required parameter of {a.tool}",
                "ask",
            )
            return
        if any(
            c.tool == a.tool
            for c in (*bp.calls, *(c for t in bp.history for c in t.tool_calls))
        ):
            self.issue(
                "ask_tool_called",
                f"{a.tool} is planned or in the history, so the value is not missing",
                "ask",
            )
        prop = params["properties"][a.param]
        app, coll = (
            (prop["x-ref"].split(".", 1) + [""])[:2] if prop.get("x-ref") else ("", "")
        )
        candidates = list(prop.get("enum", ()))
        rows = self.world.entities.get(app, {}).get(coll, ()) if coll else ()
        if coll:
            candidates += [r["id"] for r in rows] + [
                v
                for r in rows
                for v in r.values()
                if isinstance(v, str) and len(v) >= 3
            ]
        if (coll and len(rows) < 2) or (prop.get("enum") and len(prop["enum"]) < 2):
            self.issue(
                "ask_derivable",
                f"{a.param} has a single possible value, so it is derivable",
                "ask",
            )
        if cell.ask_kind == "not_found":
            self._not_found(results)
            return
        if (cell.ask_kind or "missing_value") == "ambiguous_ref":
            if not coll or not ambiguous_reads(bp.calls, results, app, coll):
                self.issue(
                    "ask_not_ambiguous",
                    f"no planned {app or 'x-ref'} read lists >=2 {coll or 'matching'} "
                    f"entities for {a.param}",
                    "ask",
                )
            return
        said = _fold(" ".join([*bp.must_say, *(t.text_en for t in bp.history)]))
        stated = [
            c
            for c in candidates
            if _fold(c) and re.search(rf"(?<!\w){re.escape(_fold(c))}(?!\w)", said)
        ]
        if stated:
            self.issue(
                "ask_value_stated",
                f"{a.param} can be taken from the utterance or history ({stated[0]!r})",
                "ask",
            )


    def _empty(self) -> None:
        e = self.bp.empty
        if e.kind != "no_capability":
            return
        if not self.bp.expected_effect:
            self.issue(
                "empty_no_claim",
                "a no_capability session must claim the effect no installed tool provides",
                "empty",
            )
            return
        have = set()
        for app in self.installed:
            spec = self.rt.spec_of(app)
            for t in spec.tools if spec else ():
                ef = t.effect
                if ef.kind == "book":
                    have |= {
                        ("created", ef.booking_collection),
                        ("patched", ef.collection),
                    }
                else:
                    have |= {
                        (change, ef.collection)
                        for change in EFFECT_CHANGES.get(ef.kind, ())
                    }
        for c in self.bp.expected_effect:
            if (c.change, c.collection) in have:
                self.issue(
                    "empty_capability_present",
                    f"an installed tool can already do {c.change} on {c.collection}",
                    "empty",
                )


    def _claim_id(self, claim: EffectClaim, results: list[dict]) -> str | None:
        ref = claim.id_ref
        if not ref:
            return None
        m = re.fullmatch(r"@(\d+)\.(.+)", ref)
        if not m:
            return ref
        ok, v = (
            get_path(results[int(m.group(1))], m.group(2))
            if int(m.group(1)) < len(results)
            else (False, None)
        )
        if not ok:
            self.issue(
                "effect_id_ref", f"id_ref {ref!r} does not resolve", "expected_effect"
            )
        return v if ok else None

    def _effects(self, entries: list, results: list[dict]) -> None:

        checked = self.cell.behaviour == "act" or (
            self.cell.behaviour == "ask" and self.cell.writes > 0
        )
        claims = self.bp.expected_effect if checked else ()
        if self.bp.empty is not None and self.bp.empty.kind == "no_capability":
            claims = ()
        free = list(entries)
        for n, c in enumerate(claims):
            want_id = self._claim_id(c, results)
            changes = (
                {"created"}
                if c.change == "created"
                else {"deleted"}
                if c.change == "deleted"
                else {"patched"}
            )
            hit = next(
                (
                    e
                    for e in free
                    if e[0] == c.app
                    and e[1] == c.collection
                    and e[2] in changes
                    and (want_id is None or e[3] == want_id)
                    and all(k in e[4] and _veq(e[4][k], v) for k, v in c.fields.items())
                ),
                None,
            )
            if hit is None:
                self.issue(
                    "effect_missing",
                    f"no {c.change} on {c.app}.{c.collection} matches the claim",
                    f"expected_effect[{n}]",
                )
            else:
                free.remove(hit)
        for app, coll, change, i, _ in free:
            self.issue(
                "effect_unclaimed",
                f"{change} {app}.{coll}[{i}] happened but is not claimed",
                "expected_effect",
            )

    def _derivations(self) -> None:
        for n, d in enumerate(self.bp.derivations):
            v = calc_value(d.expr, self.now, spoken=self.spoken)
            if v is None:
                self.issue(
                    "calc_unparsable",
                    f"cannot evaluate {d.expr!r}",
                    f"derivations[{n}]",
                )
            elif not same_value(v, d.result):
                self.issue(
                    "calc_mismatch",
                    f"{d.expr!r} = {v!r}, not {d.result!r}",
                    f"derivations[{n}]",
                )

    def _provenance(self, provenance: dict[str, str]) -> None:
        if self.cell.behaviour != "act":
            return
        missing = set(self.cell.provenance) - set(provenance.values())
        for kind in sorted(missing):
            self.issue(
                "provenance_missing", f"no write argument has provenance {kind!r}"
            )


def listed_ids(result: Any, coll: str) -> list[str]:

    rows = result.get(coll) if isinstance(result, dict) else None
    return (
        [r["id"] for r in rows if isinstance(r, dict) and "id" in r]
        if isinstance(rows, list)
        else []
    )


def ambiguous_reads(
    calls: Sequence[PlannedCall], results: Sequence[Any], app: str, coll: str
) -> list[list[str]]:

    return [
        ids
        for c, res in zip(calls, results)
        if c.tool.split(".", 1)[0] == app
        for ids in [listed_ids(res, coll)]
        if len(ids) >= 2
    ]


def read_sweep(rt: Runtime, world: WorldSpec, installed: Sequence[str]) -> list[Any]:

    env = rt.synth_env("read_sweep", world, installed)
    out: list[Any] = []
    for app in installed:
        spec = rt.spec_of(app)
        for tool in spec.tools if spec else ():
            if tool.kind != "read":
                continue
            e, name = tool.effect, f"{app}.{tool.name}"
            rows = world.entities.get(app, {}).get(e.collection, ())
            if e.kind == "get":
                tries = [{e.id_param: r["id"]} for r in rows if "id" in r]
            else:
                tries = [{}] + [
                    {f.param: r[f.field] for f in e.filters if f.field in r}
                    for r in rows
                ]
            valid = [a for a in tries if env.validate(name, a)["ok"]]
            out += (
                [env.call(name, a) for a in valid]
                if valid
                else [{e.collection: list(rows)}]
            )
    return out


def execute_blueprint(
    rt: Runtime, world: WorldSpec, installed: Sequence[str], bp: Blueprint, cell: Cell
) -> Answer | list[FeedbackIssue]:

    ex = _Executor(rt, world, installed, bp, cell)
    answer = ex.run()
    return ex.issues if ex.issues else answer
