from __future__ import annotations

import re
from collections.abc import Iterable
from collections.abc import Mapping
from typing import Any

from modules.datagen.checks.episode.textutil import contains_term
from modules.datagen.contracts.episodes.gen import AppSpecGen
from modules.datagen.contracts.episodes.gen import ParamGen
from modules.datagen.contracts.episodes.gen import ToolGen
from modules.datagen.sources.authored.flows import Flow
from modules.datagen.sources.authored.flows import expected_kinds
from modules.datagen.sources.authored.pack import ROLES
from modules.datagen.sources.authored.pack import AuthoredPack
from modules.datagen.sources.authored.pack import FlowDoc
from modules.datagen.sources.authored.pack import LinkDoc
from modules.datagen.sources.authored.pack import PackIssue
from modules.datagen.sources.authored.pack import ScenarioDoc
from modules.datagen.sources.authored.tables import SlotPlan
from modules.datagen.world.appspec import TEMPORAL_FORMATS
from modules.datagen.world.appspec import main_app_param_gaps
from modules.datagen.world.lint import _EXACT_NAME_TOKENS


TOOLS_PER_APP = (3, 6)
PARAMS_PER_TOOL = (1, 4)


ID_NAME_TOKENS = frozenset(_EXACT_NAME_TOKENS | {"plate", "ma", "sdt", "otp"})


APP_ID_RE = re.compile(r"^[a-z][a-z0-9]*(?:_[a-z0-9]+)+$")

ENUM_MAPPING_MIN_VALUES = 3

RELATIVE_TIME_FORMATS = ("date-time",)

MIN_CROSS_APP_LINKS = 6
MIN_CROSS_APP_LINK_KINDS = 3


SIZE_CAPS = {2: (5, 2), 3: (6, 3)}


HARD_PHENOMENA = frozenset({"T6", "T8", "T18", "N3", "N4"})
MAX_HARD_PHENOMENA = 1
MAX_DERIVATIONS = 1


FUZZY_REF_KINDS = frozenset({"utterance", "free_text", "history"})
PLAIN_STRING_REF_KINDS = frozenset({"result", "enum", "context", "history", "utterance"})
XREF_REF_KINDS = frozenset({"result", "history"})


WORD_BAND_EXEMPT_ASK_KINDS: frozenset[str] = frozenset()


SPOKEN_MARKERS = SENTENCE_PARTICLES + FILLERS + INFORMAL_ADDRESS


STYLE_TARGETS = {"spoken": 0.8, "chain_multi_app_min": 0.55}


def _key(slot: str | SlotPlan | None) -> str | None:
    return slot.key if isinstance(slot, SlotPlan) else slot


def _app(tool: str) -> str:
    return tool.split(".", 1)[0]


def _tools(specs: Iterable[AppSpecGen]) -> dict[str, ToolGen]:

    return {f"{s.app_id}.{t.name}": t for s in specs for t in s.tools}


def _param(tool: ToolGen, name: str) -> ParamGen | None:
    return next((p for p in tool.params if p.name == name), None)


def _has_any(text: str, terms: Iterable[str]) -> bool:
    return any(contains_term(text, t) for t in terms)


def _name_tokens(name: str) -> list[str]:

    return re.findall(r"[a-z0-9]+", re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name).lower())


def identifier_like(name: str) -> bool:

    tokens = _name_tokens(name)
    joined = f"_{'_'.join(tokens)}_"
    return bool(set(tokens) & ID_NAME_TOKENS) or any(f"_{p}_" in joined for p in ID_NAME_PHRASES)


def free_text_param(p: ParamGen) -> bool:

    return p.type == "string" and not p.enum and not p.format and not p.x_ref_collection and not identifier_like(p.name)


def _one_of(pack: AuthoredPack) -> bool:
    for spec in pack.apps.values():
        for t in spec.tools:
            groups = [p.one_of_group for p in t.params if p.one_of_group]
            if any(groups.count(g) >= 2 for g in groups):
                return True
    return False


def _near_duplicate_tools(pack: AuthoredPack) -> bool:
    for spec in pack.apps.values():
        cols = [t.effect.collection for t in spec.tools if t.kind == "write"]
        if len(cols) != len(set(cols)):
            return True
    return False


def _overlapping_apps(pack: AuthoredPack) -> bool:

    writes = [
        (spec.app_id, t.effect.kind, {p.name for p in t.params})
        for spec in pack.apps.values()
        for t in spec.tools
        if t.kind == "write"
    ]
    return any(
        a1 != a2 and k1 == k2 and n1 & n2
        for i, (a1, k1, n1) in enumerate(writes)
        for a2, k2, n2 in writes[i + 1 :]
    )


def _enum_mapping(pack: AuthoredPack) -> bool:
    return any(
        p.required and p.enum and len(p.enum) >= ENUM_MAPPING_MIN_VALUES
        for spec in pack.apps.values()
        for t in spec.tools
        for p in t.params
    )


def _amount_from_result(pack: AuthoredPack) -> bool:
    tools = _tools(pack.apps.values())
    for link in pack.links:
        t = tools.get(link.target_tool)
        p = _param(t, link.target_param) if t else None
        if t and t.kind == "write" and p and p.type in ("integer", "number"):
            return True
    return False


def _relative_time(pack: AuthoredPack) -> bool:
    return any(
        p.format in RELATIVE_TIME_FORMATS
        for spec in pack.apps.values()
        for t in spec.tools
        if t.kind == "write"
        for p in t.params
    )


def app_issues(pack: AuthoredPack) -> list[PackIssue]:

    out: list[PackIssue] = []
    roles = [r for r in ROLES if r in pack.apps]
    for role in roles:
        out += _spec_issues(role, pack.apps[role])
    ids = [pack.apps[r].app_id for r in roles]
    for dup in sorted({i for i in ids if ids.count(i) > 1}):
        out.append(PackIssue(path="apps", code="app_id_duplicate", message=f"app id {dup!r} is used twice"))
    if "M" in pack.apps:
        out += [PackIssue(path="apps/M.json", code="main_params", message=m) for m in main_app_param_gaps(pack.apps["M"])]
    if pack.family is not None:
        for label in pack.family.traps:
            check = TRAPS.get(label)
            if check is None:
                out.append(
                    PackIssue(path="family.json", code="trap_unknown", message=f"{label!r}; known: {', '.join(TRAPS)}")
                )
            elif not check(pack):
                out.append(
                    PackIssue(path="family.json", code="trap_missing", message=f"{label}: needs {_TRAP_HINT[label]}")
                )
    return out


def _kind_fits(kind: str, p: ParamGen) -> bool:
    if p.type not in LINK_PARAM_TYPES[kind]:
        return False
    return (p.format in TEMPORAL_FORMATS) if kind == "datetime" else True


def link_shape_issues(pack: AuthoredPack) -> list[PackIssue]:

    path = "links.json"
    tools = _tools(pack.apps.values())
    hub = pack.apps["H"].app_id if "H" in pack.apps else None
    out: list[PackIssue] = []
    cross: list[LinkDoc] = []

    def bad(code: str, msg: str) -> None:
        out.append(PackIssue(path=path, code=code, message=msg))

    for i, link in enumerate(pack.links):
        edge = f"link {i} ({link.source_tool} -> {link.target_tool}.{link.target_param})"
        src, tgt = tools.get(link.source_tool), tools.get(link.target_tool)
        for name, tool in ((link.source_tool, src), (link.target_tool, tgt)):
            if tool is None:
                bad("link_unknown_tool", f"{edge}: {name!r} is not a tool of the family")
        if src is None or tgt is None:
            continue
        ok = True
        if src.kind != "read":
            ok = False
            bad("link_source_not_read", f"{edge}: the source must be a read tool")
        p = _param(tgt, link.target_param)
        if p is None:
            bad("link_unknown_param", f"{edge}: {link.target_tool} has no param {link.target_param!r}")
            continue
        if not _kind_fits(link.kind, p):
            ok = False
            fmt = f" ({p.format})" if p.format else ""
            bad("link_kind_mismatch", f"{edge}: kind {link.kind} does not fit a {p.type}{fmt} param")
        if ok and _app(link.source_tool) != _app(link.target_tool):
            cross.append(link)
    if len(cross) < MIN_CROSS_APP_LINKS:
        bad("links_cross_app", f"{len(cross)} valid cross-app edges; the family needs at least {MIN_CROSS_APP_LINKS}")
    kinds = sorted({link.kind for link in cross})
    if len(kinds) < MIN_CROSS_APP_LINK_KINDS:
        bad(
            "links_kinds",
            f"cross-app edges carry {len(kinds)} value kind(s) ({', '.join(kinds) or 'none'}); "
            f"at least {MIN_CROSS_APP_LINK_KINDS} needed",
        )
    if hub:
        if not any(_app(link.source_tool) == hub for link in cross):
            bad("links_direction", "no edge from the hub app to another app")
        if not any(_app(link.target_tool) == hub for link in cross):
            bad("links_direction", "no edge from another app to the hub app")
    return out


def bridge_issues(
    doc: FlowDoc,
    links: Iterable[LinkDoc],
    roles: Mapping[str, str],
    slot: str | SlotPlan | None = None,
) -> list[PackIssue]:

    path = _flow_path(slot)
    declared = {(link.source_tool, link.target_tool, link.target_param) for link in links}
    role_of = {app: role for role, app in roles.items()}
    calls = doc.blueprint.calls
    out: list[PackIssue] = []
    for i, call in enumerate(calls):
        for name, ref in call.args.items():
            if ref.kind != "result" or ref.step is None or not 0 <= ref.step < len(calls):
                continue
            src = calls[ref.step].tool
            if _app(src) == _app(call.tool) or (src, call.tool, name) in declared:
                continue
            a, b = role_of.get(_app(src), "?"), role_of.get(_app(call.tool), "?")
            out.append(
                PackIssue(
                    path=path,
                    code="bridge_undeclared",
                    message=f"call {i} {call.tool}.{name} takes a result of call {ref.step} ({src}, {a} -> {b}) "
                    "through no link of links.json",
                )
            )
    return out


def size_issues(
    doc: FlowDoc,
    flow: Flow,
    slot: str | SlotPlan | None = None,
    *,
    tool_kinds: Mapping[str, str] | None = None,
) -> list[PackIssue]:

    path = _flow_path(slot)
    bp = doc.blueprint
    out: list[PackIssue] = []

    def bad(code: str, msg: str) -> None:
        out.append(PackIssue(path=path, code=code, message=f"{flow.id}: {msg}"))

    apps = {_app(c.tool) for c in bp.calls} | ({_app(bp.ask.tool)} if bp.ask else set())
    if tool_kinds is not None and all(c.tool in tool_kinds for c in bp.calls):
        writes = sum(tool_kinds[c.tool] == "write" for c in bp.calls)
    else:
        kinds = expected_kinds(flow, len(bp.calls))
        writes = sum(k == "write" for k in kinds) if kinds is not None else doc.cell.writes + int(doc.twin)
    max_calls, max_writes = SIZE_CAPS[3 if len(apps) >= 3 else 2]
    if len(bp.calls) > max_calls:
        bad("size_calls", f"{len(bp.calls)} calls on {len(apps)} app(s); train caps it at {max_calls}")
    if writes > max_writes:
        bad("size_writes", f"{writes} writes on {len(apps)} app(s); train caps it at {max_writes}")
    hard = sorted((set(doc.cell.phenomena) | set(bp.phenomena)) & HARD_PHENOMENA)
    allowed = MAX_HARD_PHENOMENA
    if isinstance(slot, SlotPlan):
        allowed = max(allowed, len(set(slot.phenomena) & HARD_PHENOMENA))
    if len(hard) > allowed:
        bad("size_phenomena", f"{len(hard)} hard phenomena ({', '.join(hard)}); at most {allowed} beside the app link")
    if len(bp.derivations) > MAX_DERIVATIONS:
        bad("size_derivations", f"{len(bp.derivations)} derivations; at most {MAX_DERIVATIONS} derived value")
    return out


def gold_convention_issues(
    doc: FlowDoc,
    specs: Mapping[str, AppSpecGen],
    slot: str | SlotPlan | None = None,
) -> list[PackIssue]:

    path = _flow_path(slot)
    tools = _tools(specs.values())
    out: list[PackIssue] = []
    for i, call in enumerate(doc.blueprint.calls):
        tool = tools.get(call.tool)
        if tool is None or tool.kind != "write":
            continue
        for name, ref in call.args.items():
            p = _param(tool, name)
            if p is None:
                continue
            rules = []
            if p.fuzzy:
                rules.append(("fuzzy", FUZZY_REF_KINDS))
            elif p.type == "string" and not p.enum and not p.format and not p.x_ref_collection:
                rules.append(("exact string", PLAIN_STRING_REF_KINDS))
            if p.x_ref_collection:
                rules.append(("x-ref", XREF_REF_KINDS))
            for what, allowed in rules:
                if ref.kind not in allowed:
                    out.append(
                        PackIssue(
                            path=path,
                            code="gold_ref_kind",
                            message=f"call {i} {call.tool}.{name} ({what} param) takes a {ref.kind} value; "
                            f"allowed: {', '.join(sorted(allowed))}",
                        )
                    )
    return out


def _band(flow: Flow, multi_app: bool) -> tuple[int, int]:
    if flow.behaviour == "empty":
        return WORD_BANDS["empty"]
    return WORD_BANDS["multi" if multi_app else "single"]


def _quantiles(xs: list[int], qs: tuple[float, ...] = (0.1, 0.5, 0.9)) -> dict[str, float]:

    if not xs:
        return {f"p{round(q * 100)}": 0.0 for q in qs}
    s = sorted(xs)
    out = {}
    for q in qs:
        pos = q * (len(s) - 1)
        i = int(pos)
        j = min(i + 1, len(s) - 1)
        out[f"p{round(q * 100)}"] = round(s[i] + (s[j] - s[i]) * (pos - i), 2)
    return out


def _texts(items: Iterable[Any]) -> list[dict]:

    rows = []
    for item in items:
        if isinstance(item, AuthoredPack):
            pairs = [(item.flows.get(k), sc) for k, sc in sorted(item.scenarios.items())]
        elif isinstance(item, ScenarioDoc):
            pairs = [(None, item)]
        else:
            raise TypeError(f"style_summary takes packs or scenarios, not {type(item).__name__}")
        for doc, sc in pairs:
            for req in sc.requests.values():
                for v in req.variants:
                    multi = doc.cell.multi_app if doc is not None else None
                    rows.append({"style": sc.style, "text": v.audio_text, "multi_app": multi})
    return rows


def style_summary(packs_or_scenarios: Iterable[AuthoredPack | ScenarioDoc]) -> dict:

    rows = _texts(packs_or_scenarios)
    n = len(rows)

    def share(pred, sub=None) -> float:
        pool = rows if sub is None else sub
        return round(sum(1 for r in pool if pred(r)) / len(pool), 4) if pool else 0.0

    spoken = [r for r in rows if r["style"] == "spoken"]
    multi = [r for r in rows if r["multi_app"] is True]
    single = [r for r in rows if r["multi_app"] is False]
    words = lambda pool: [len(r["text"].split()) for r in pool]
    return {
        "texts": n,
        "spoken": share(lambda r: r["style"] == "spoken"),
        "filler": share(lambda r: _has_any(r["text"], FILLERS)),
        "filler_spoken": share(lambda r: _has_any(r["text"], FILLERS), spoken),
        "chain": share(lambda r: _has_any(r["text"], CHAIN_WORDS)),
        "chain_multi_app": share(lambda r: _has_any(r["text"], CHAIN_WORDS), multi),
        "self_correction": share(lambda r: _has_any(r["text"], SELF_CORRECTION_CUES)),
        "digit": share(lambda r: re.search(r"\d", r["text"]) is not None),
        "digit_spoken": share(lambda r: re.search(r"\d", r["text"]) is not None, spoken),
        "words": _quantiles(words(rows)),
        "words_single_app": _quantiles(words(single)),
        "words_multi_app": _quantiles(words(multi)),
        "train": dict(TRAIN_STYLE),
        "targets": dict(STYLE_TARGETS),
    }
