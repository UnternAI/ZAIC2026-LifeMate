from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import json
import math
import random
from typing import Any

from modules.datagen.world.appspec import AppSpec


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


@dataclass(frozen=True)
class WorkflowStep:


    step_id: str
    app_id: str
    tool_name: str
    depends_on: tuple[str, ...] = ()
    children: tuple[WorkflowStep, ...] = ()
    schema: Mapping[str, Any] = field(default_factory=dict)


def structural_fingerprint(
    apps: AppSpec | Sequence[AppSpec], *, workflow: Sequence[WorkflowStep] = ()
) -> str:

    apps = (apps,) if isinstance(apps, AppSpec) else tuple(apps)
    labels: list[str] = []
    edges: list[tuple[int, str, int]] = []

    def node(label: Any) -> int:
        labels.append(_digest(label))
        return len(labels) - 1

    def edge(a: int, kind: str, b: int) -> None:
        edges.append((a, kind, b))

    app_nodes, tools = {}, {}
    if len({a.id for a in apps}) != len(apps):
        raise ValueError("duplicate app identity")
    for app in apps:
        an = app_nodes[app.id] = node("app")
        cols = {c.name: node("collection") for c in app.collections}
        fields = {}
        for c in app.collections:
            edge(an, "collection", cols[c.name])
            fields[c.name, "id"] = node(["field", "implicit_id", "string"])
            edge(cols[c.name], "field", fields[c.name, "id"])
            for f in c.fields:
                fn = fields[c.name, f.name] = node(["field", f.type, f.enum])
                edge(cols[c.name], "field", fn)
                if f.ref_collection:
                    edge(fn, "ref", cols[f.ref_collection])
        for tool in app.tools:
            tn = tools[app.id, tool.name] = node(["tool", tool.kind])
            edge(an, "tool", tn)
            params, groups = {}, {}
            for p in tool.params:
                pd = p.model_dump(
                    exclude={"name", "description", "x_ref_collection", "one_of_group"}
                )
                pn = params[p.name] = node(["param", pd])
                edge(tn, "param", pn)
                if p.x_ref_collection:
                    edge(pn, "ref", cols[p.x_ref_collection])
                if p.one_of_group:
                    gn = groups.setdefault(p.one_of_group, None)
                    if gn is None:
                        gn = groups[p.one_of_group] = node("one_of")
                        edge(tn, "alternative", gn)
                    edge(gn, "member", pn)
            e = tool.effect.model_dump()
            en = node(["effect", e["kind"], e.get("bounds")])
            edge(tn, "effect", en)
            edge(en, "collection", cols[e["collection"]])
            if "booking_collection" in e:
                edge(en, "booking_collection", cols[e["booking_collection"]])
            for key in ("id_param", "delta_param"):
                if key in e:
                    edge(en, key, params[e[key]])
            for key in ("counter_field", "capacity_field"):
                if key in e:
                    edge(en, key, fields[e["collection"], e[key]])
            target = e.get("booking_collection", e["collection"])
            for name, source in e.get("field_map", {}).items():
                mn = node("mapping")
                edge(en, "mapping", mn)
                edge(mn, "target", fields[target, name])
                edge(
                    mn,
                    "source",
                    node(["literal", source])
                    if source.startswith("@")
                    else params[source],
                )
            for name, value in e.get("require", {}).items():
                rn = node(["require", value])
                edge(en, "precondition", rn)
                edge(rn, "field", fields[e["collection"], name])
            for f in e.get("filters", ()):
                fn = node(["filter", f["op"]])
                edge(en, "filter", fn)
                edge(fn, "param", params[f["param"]])
                edge(fn, "field", fields[e["collection"], f["field"]])
    steps, pending = {}, []
    root = node("workflow")

    def visit(items: Sequence[WorkflowStep], parent: int) -> None:
        for index, step in enumerate(items):
            if step.step_id in steps:
                raise ValueError("duplicate workflow step identity")
            sn = steps[step.step_id] = node(["step", step.schema])
            edge(parent, f"child:{index}", sn)
            edge(sn, "uses", tools[step.app_id, step.tool_name])
            pending.append((sn, step.depends_on))
            visit(step.children, sn)

    visit(workflow, root)
    for sn, dependencies in pending:
        if len(set(dependencies)) != len(dependencies):
            raise ValueError("duplicate dependency")
        for dep in dependencies:
            if dep not in steps:
                raise ValueError("unknown dependency")
            edge(sn, "depends_on", steps[dep])

    colors = labels
    adjacency: list[list[tuple[str, str, int]]] = [[] for _ in labels]
    for a, kind, b in edges:
        adjacency[a].append(("out", kind, b))
        adjacency[b].append(("in", kind, a))
    for _ in labels:
        colors = [
            _digest(
                [
                    colors[i],
                    sorted(
                        (direction, kind, colors[j]) for direction, kind, j in links
                    ),
                ]
            )
            for i, links in enumerate(adjacency)
        ]
    return _digest(
        [
            "structural-wl-v1",
            sorted(colors),
            sorted((colors[a], k, colors[b]) for a, k, b in edges),
        ]
    )


@dataclass(frozen=True)
class OwnerReceipt:
    owner: str
    subject_sha256: str
    check: str
    status: str
    evidence_refs: tuple[str, ...]
    observation: Mapping[str, Any] | None = None


ReceiptResolver = Callable[[str], OwnerReceipt | None]


def _receipt(
    resolve: ReceiptResolver, ref: str, owner: str, subject: str, check: str
) -> OwnerReceipt | None:
    r = resolve(ref) if ref else None
    return (
        r
        if (
            isinstance(r, OwnerReceipt)
            and r.owner == owner
            and r.subject_sha256 == subject
            and r.check == check
            and r.status == "pass"
            and r.evidence_refs
            and all(r.evidence_refs)
        )
        else None
    )


@dataclass(frozen=True)
class TransformationAudit:
    transformation: str
    source_owner: str
    original_sha256: str
    transformed_sha256: str
    applicability_ref: str
    original_execution_ref: str
    transformed_execution_ref: str


    @property
    def pair_sha256(self) -> str:
        return _digest(
            [self.transformation, self.original_sha256, self.transformed_sha256]
        )


def audit_transformation(
    audit: TransformationAudit,
    *,
    resolve: ReceiptResolver,
    relation: Callable[[Mapping[str, Any], Mapping[str, Any]], bool],
) -> dict:

    app = _receipt(
        resolve,
        audit.applicability_ref,
        audit.source_owner,
        audit.pair_sha256,
        f"applicability:{audit.transformation}",
    )
    base = _receipt(
        resolve,
        audit.original_execution_ref,
        audit.source_owner,
        audit.original_sha256,
        "execution",
    )
    twin = _receipt(
        resolve,
        audit.transformed_execution_ref,
        audit.source_owner,
        audit.transformed_sha256,
        "execution",
    )
    if (
        app is None
        or base is None
        or twin is None
        or base.observation is None
        or twin.observation is None
    ):
        return {
            "status": "unknown",
            "reason": "missing trusted applicability/execution evidence",
            "pair_sha256": audit.pair_sha256,
        }
    passed = relation(base.observation, twin.observation)
    if type(passed) is not bool:
        raise ValueError("relation must return a boolean")
    return {
        "status": "pass" if passed else "fail",
        "pair_sha256": audit.pair_sha256,
        "evidence_refs": [
            audit.applicability_ref,
            audit.original_execution_ref,
            audit.transformed_execution_ref,
        ],
    }


@dataclass(frozen=True)
class StructuralCandidate:
    candidate_id: str
    subject_sha256: str
    source_owner: str
    correctness_ref: str
    fingerprint: str
    capabilities: frozenset[str]
    difficulty: str
    estimated_training_utility: float = 0.0


@dataclass(frozen=True)
class SelectionPolicy:
    size: int
    capability_floors: Mapping[str, int] = field(default_factory=dict)
    difficulty_floors: Mapping[str, int] = field(default_factory=dict)
    seed: int = 0
    strategy: str = "diversity"
    max_search_nodes: int = 100_000


def select_candidates(
    candidates: Sequence[StructuralCandidate],
    policy: SelectionPolicy,
    *,
    resolve: ReceiptResolver,
) -> dict:

    floors = [*policy.capability_floors.values(), *policy.difficulty_floors.values()]
    if (
        type(policy.size) is not int
        or policy.size < 0
        or any(type(v) is not int or v < 0 for v in floors)
        or policy.strategy not in {"diversity", "uniform"}
        or policy.max_search_nodes < 1
    ):
        raise ValueError("invalid selection policy")
    if len({c.candidate_id for c in candidates}) != len(candidates):
        raise ValueError("duplicate candidate identity")
    if any(not math.isfinite(c.estimated_training_utility) for c in candidates):
        raise ValueError("nonfinite utility")
    qualified = [
        c
        for c in candidates
        if _receipt(
            resolve, c.correctness_ref, c.source_owner, c.subject_sha256, "correctness"
        )
    ]
    rng = random.Random(policy.seed)
    qualified.sort(key=lambda c: c.candidate_id)
    rng.shuffle(qualified)
    visited, exhausted = 0, False

    def satisfied(chosen: list[StructuralCandidate]) -> bool:
        return all(
            sum(k in c.capabilities for c in chosen) >= n
            for k, n in policy.capability_floors.items()
        ) and all(
            sum(c.difficulty == k for c in chosen) >= n
            for k, n in policy.difficulty_floors.items()
        )

    def search(
        chosen: list[StructuralCandidate], remaining: list[StructuralCandidate]
    ) -> list[StructuralCandidate] | None:
        nonlocal visited, exhausted
        visited += 1
        if visited > policy.max_search_nodes:
            exhausted = True
            return None
        if len(chosen) == policy.size:
            return chosen if satisfied(chosen) else None
        slots = policy.size - len(chosen)
        if len(remaining) < slots or not satisfied(chosen + remaining):
            return None
        options = list(remaining)
        if policy.strategy == "diversity":
            seen = Counter(c.fingerprint for c in chosen)
            caps = Counter(k for c in chosen for k in c.capabilities)
            diff = Counter(c.difficulty for c in chosen)

            def rank(c: StructuralCandidate) -> tuple:
                deficit = sum(
                    caps[k] < n
                    for k, n in policy.capability_floors.items()
                    if k in c.capabilities
                ) + int(
                    diff[c.difficulty] < policy.difficulty_floors.get(c.difficulty, 0)
                )
                return (-deficit, seen[c.fingerprint], -c.estimated_training_utility)

            options.sort(key=rank)
        for c in options:

            index = options.index(c)
            result = search(chosen + [c], options[index + 1 :])
            if result is not None:
                return result
            if exhausted:
                return None
        return None

    selected = search([], qualified)
    return {
        "status": "pass"
        if selected is not None
        else "unknown"
        if exhausted
        else "fail",
        "reason": "selected"
        if selected is not None
        else "search budget exhausted"
        if exhausted
        else "infeasible floors/size",
        "selected_ids": [c.candidate_id for c in selected or []],
        "qualified": len(qualified),
        "rejected_unqualified": len(candidates) - len(qualified),
        "verified_data_quality": {
            "scope": "source-owner correctness receipts",
            "qualified": len(qualified),
        },
        "estimated_training_utility": {
            c.candidate_id: c.estimated_training_utility for c in selected or []
        },
        "measured_student_effectiveness": {"status": "not_measured"},
        "strategy": policy.strategy,
        "seed": policy.seed,
    }
