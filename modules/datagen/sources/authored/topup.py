from __future__ import annotations

import dataclasses
import json
import re
from collections import Counter
from collections.abc import Iterable
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any

from modules.datagen.checks.episode.textutil import _DIGITS
from modules.datagen.checks.episode.textutil import digitize
from modules.datagen.checks.episode.textutil import norm
from modules.datagen.checks.episode.textutil import spoken_value_in
from modules.datagen.checks.episode.textutil import times_in_text
from modules.datagen.sources.authored import known as known_tools
from modules.datagen.sources.authored import lints
from modules.datagen.sources.authored import tables
from modules.datagen.sources.authored import translation
from modules.datagen.sources.authored.flows import uses_t
from modules.datagen.sources.authored.known import collections as t_collections
from modules.datagen.sources.authored.pack import AuthoredPack
from modules.datagen.sources.authored.pack import PackIssue
from modules.datagen.sources.authored.pack import is_topup_key
from modules.datagen.sources.authored.pack import parse_slot
from modules.datagen.world.appspec import TEMPORAL_FORMATS

if TYPE_CHECKING:
    from modules.datagen.sources.authored.check import CheckState
    from modules.datagen.sources.authored.tables import SlotPlan

ASK_WORDS = (22, 19)


WRITE_ARGS = (2, 3)

OPTIONAL_KINDS = ("utterance", "enum")


_LOOKUP_NAME = re.compile(r"(^|_)(id|code|ref|ma)(_|$)", re.I)


VOICE_ABSOLUTE = ("year_said_pct", "written_punct_pct")
SAME_ENDING_MAX = 0.5
SAME_ENDING_FROM = 3


def write_args_band(tool: Any, own: bool = False) -> tuple[int, int, int]:

    required = sum(bool(p.required) for p in tool.params)
    return WRITE_ARGS[0], max(WRITE_ARGS[1], required + own), required


def reference_kinds(calls: Iterable[tuple[str, dict[str, str]]]) -> dict[tuple[str, str], set[str]]:

    out: dict[tuple[str, str], set[str]] = {}
    for tool, kinds in calls:
        for name, kind in kinds.items():
            out.setdefault((tool, name), set()).add(kind)
    return out


def is_lookup(name: str, description: str | None, typed: bool, kinds: Iterable[str]) -> bool:

    kinds = set(kinds)
    if typed:
        return True
    if kinds & set(SAID_KINDS):
        return False
    if "result" in kinds:
        return True
    return bool(_LOOKUP_TEXT.search(description or "") or _LOOKUP_NAME.search(name))


def feeding_reads(edges: Iterable[tuple[str, str, str]], main: str | None, tool: str, rows: Sequence[str]) -> list[str]:

    fed: dict[str, set[str]] = {}
    for source, target, param in edges:
        if target == tool and param in rows and main and source.startswith(main + "."):
            fed.setdefault(source, set()).add(param)
    return sorted(s for s, got in fed.items() if got >= set(rows))


def _rows_of(result: Any) -> list:

    if isinstance(result, dict):
        lists = [v for v in result.values() if isinstance(v, list)]
        if lists:
            return list(lists[0])
        items = [v for v in result.values() if isinstance(v, dict)]
        return items[:1] or ([result] if "id" in result else [])
    return list(result) if isinstance(result, list) else []


def named_row(rows: Sequence[Any], said: Iterable[Any]) -> tuple[int | None, list[list[str]]]:

    names = [str(v) for v in said if str(v).strip() and not re.fullmatch(r"[\d\s.,:+-]+", str(v))]
    held = [[v for v in names if _holds(v, [row])] for row in rows]
    if len(rows) == 1:
        return 0, held
    best = max((len(h) for h in held), default=0)
    top = [n for n, h in enumerate(held) if len(h) == best]
    return (top[0] if best and len(top) == 1 else None), held


def spells(text: str, digits: str) -> bool:

    runs, run = [], ""
    for tok in lints._tokens(text):
        d = SPOKEN_DIGITS.get(tok, tok if tok.isdigit() else None)
        if d is None:
            runs, run = [*runs, run], ""
        else:
            run += d
    return digits in [*runs, run]


def pack_reference_kinds(pack: AuthoredPack) -> dict[tuple[str, str], set[str]]:

    calls = []
    for key, doc in pack.flows.items():
        if is_topup_key(key):
            continue
        bp = doc.blueprint
        calls += [(c.tool, {n: r.kind for n, r in c.args.items()}) for c in [*bp.calls, *(c for t in bp.history for c in t.tool_calls)]]
    return reference_kinds(calls)


def ask_options(pack: AuthoredPack, rule: str) -> list[tuple[str, str, str, list[str]]]:

    if "M" not in pack.apps:
        return []
    main, used = pack.apps["M"], pack_reference_kinds(pack)
    fed = {(link.target_tool, link.target_param) for link in pack.links if lints._app(link.source_tool) != main.app_id}
    out = []
    for t in main.tools:
        full = f"{main.app_id}.{t.name}"
        rows = [p.name for p in t.params if p.required and is_lookup(p.name, p.description, bool(p.x_ref_collection), used.get((full, p.name), ()))]
        for p in t.params:
            temporal_ok = rule == "ask_other_app" and p.format in ("date", "date-time")
            if t.kind != "write" or not p.required or p.name in rows or p.enum or p.type not in ASKABLE_TYPES or (p.format and not temporal_ok):
                continue
            if rule == "ask_other_app" and (full, p.name) not in fed:
                continue
            out.append((full, p.name, ask_class(p.name, p.type, p.format, p.description, p.minimum), rows))
    return out


def _session(state: CheckState, key: str) -> dict | None:

    res = state.slots.get(key)
    sessions = (getattr(res, "report", None) or {}).get("sessions") or []
    return sessions[0] if sessions else None


def _asked(state: CheckState, key: str | None) -> tuple[str, str] | None:
    s = _session(state, key) if key else None
    return (s["ask"]["tool"], s["ask"]["param"]) if s and s.get("ask") else None


def target_of(state: CheckState, key: str) -> tuple[str, str] | None:

    pack = state.pack
    paired = tables.topup_pairs(pack.family.topup).get(key)
    if paired in pack.flows:
        return _asked(state, paired)
    doc, plan = pack.flows.get(key), tables.plan_for(pack.family.table, key, pack.family.wave, pack.family.topup)
    if doc is not None and plan is not None and "chain3_known" in plan.rules:
        return chain3_known_target(pack, doc)
    if doc is None or plan is None or "M" not in pack.apps:
        return None
    tools, main, calls = lints._flow_tools(doc, pack.apps), pack.apps["M"].app_id, doc.blueprint.calls
    last = next((i for i in reversed(range(len(calls))) if calls[i].tool in tools and tools[calls[i].tool].kind == "write" and lints._app(calls[i].tool) == main), None)
    if last is None:
        return None

    def derived(ref: Any) -> bool:
        if "from_turn" in plan.rules:
            return ref.kind == "history"
        return ref.kind == "result" and ref.step is not None and 0 <= ref.step < last and lints._app(calls[ref.step].tool) != main

    names = [n for n, r in calls[last].args.items() if derived(r)]
    return (calls[last].tool, names[0]) if len(names) == 1 else None


def _results(session: dict | None) -> tuple[list, list] | None:

    if session is None:
        return None
    history = [c.get("result") for turn in session.get("history", ()) for c in turn.get("calls", ())]
    return history, [c.get("result") for c in session.get("calls", ())]


def _holds(value: Any, things: Iterable[Any]) -> bool:
    from modules.datagen.sources.synthetic.apps import _in_results

    return _in_results(value, list(things))


def _states(text: str, value: Any) -> bool:
    from modules.datagen.sources.synthetic.apps import _states as states

    return states(text, value)


def _field_names(obj: Any) -> set[str]:

    if isinstance(obj, dict):
        return {k for k, v in obj.items() if v is not None} | {n for v in obj.values() for n in _field_names(v)}
    if isinstance(obj, (list, tuple)):
        return {n for v in obj for n in _field_names(v)}
    return set()


def _paths(obj: Any, prefix: str = "") -> list[tuple[str, Any]]:
    if isinstance(obj, dict):
        return [x for k, v in obj.items() for x in _paths(v, f"{prefix}.{k}" if prefix else str(k))]
    if isinstance(obj, (list, tuple)):
        return [x for n, v in enumerate(obj) for x in _paths(v, f"{prefix}.{n}" if prefix else str(n))]
    return [] if obj is None or isinstance(obj, bool) else [(prefix, obj)]


def _same_kind(leaf: Any, param: Any) -> bool:

    if param.format in TEMPORAL_FORMATS:
        return isinstance(leaf, str) and bool(lints._kind_values([leaf], param))
    if param.type in ("integer", "number"):
        return isinstance(leaf, (int, float))
    if param.enum:
        return leaf in param.enum
    return False


def exchanges(history_texts: Sequence[str]) -> list[str]:

    texts = [norm(t) for t in history_texts]
    return [" | ".join(texts[i : i + 2]) for i in range(0, len(texts), 2)]


def _note(state: CheckState, key: str, text: str, **facts: Any) -> None:

    state.notes.append(f"top-up {key}: {text}")
    res = state.slots.get(key)
    if res is not None and facts:
        res.report.setdefault("topup", {}).update(facts)


def turn_string_proof(state: CheckState, key: str, texts: Sequence[str], profile: Any = None) -> bool:

    from modules.datagen.checks.episode.textutil import contains_term
    from modules.datagen.checks.episode.textutil import leaves

    pack = state.pack
    doc, session = pack.flows[key], _session(state, key)
    target = target_of(state, key)
    arg = lints._derived_argument(doc, pack.apps, target)
    if arg is None or session is None:
        return False
    i, ref, param = arg
    value, turns, roles = ref.literal, session.get("history", ()), [t.role for t in doc.blueprint.history]
    if ref.kind != "history" or not isinstance(value, str) or param.type != "string" or param.format or param.enum:
        return False

    said = lambda t: contains_term(_plain(t), value) or (value.isdigit() and spells(t, value))
    at = [j for j, t in enumerate(texts) if j < len(roles) and roles[j] == "user" and said(t)]
    if len(at) != 1 or at[0] + 1 >= len(turns):
        return False
    calls = turns[at[0] + 1].get("calls", ())
    if not any(isinstance(leaf, str) and norm(leaf) == norm(value) for c in calls for _, leaf in leaves([c.get("arguments"), c.get("result")])):
        return False
    history, own = _results(session)
    others = [(c.get("arguments") or {}).get(param.name) for t in turns for c in t.get("calls", ())]
    others += lints._field_values([*history, *own[:i]], param.name)
    if profile is not None:
        others += lints._profile_candidates(profile, param, param.name)
    return all(o is None or norm(o) == norm(value) for o in others)


def turn_number_proof(state: CheckState, key: str, texts: Sequence[str], profile: Any = None, now: Any = None) -> bool:

    from modules.datagen.checks.episode.textutil import reference_year

    pack = state.pack
    doc, session = pack.flows[key], _session(state, key)
    target = target_of(state, key)
    arg = lints._derived_argument(doc, pack.apps, target)
    if arg is None or session is None:
        return False
    i, ref, param = arg
    if ref.kind != "history" or param.type not in ("integer", "number") or isinstance(ref.literal, bool) or not isinstance(ref.literal, (int, float)):
        return False
    history, own = _results(session)
    others = lints._field_values([*history, *own[:i]], param.name)
    if profile is not None:
        others += lints._profile_candidates(profile, param, param.name)
    same = all(isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) == float(ref.literal) for v in others)
    return same and lints._history_unique([_plain(t) for t in texts], param, ref.literal, reference_year(now))


def pack_voice(pack: AuthoredPack, keys: Iterable[str] | None = None) -> dict:

    requests: list[str] = []
    with_history = history_calls = 0
    every = {k: {x for r in sc.requests.values() for x in exchanges(r.history_texts)} for k, sc in pack.scenarios.items()}
    duplicates = []
    wanted = None if keys is None else set(keys)
    slots = sorted((k for k in pack.scenarios if is_topup_key(k) and (wanted is None or k in wanted)), key=parse_slot)
    for key in slots:
        sc, doc = pack.scenarios[key], pack.flows.get(key)
        requests += [v.audio_text for r in sc.requests.values() for v in r.variants]
        turns = doc.blueprint.history if doc is not None else ()
        if turns:
            with_history += 1
            history_calls += any(t.tool_calls for t in turns)
        duplicates += [f"{key} = {other}" for other, theirs in sorted(every.items()) if other != key and every[key] & theirs]
    return {"slots": slots, "requests": requests, "with_history": with_history, "history_calls": history_calls, "duplicates": duplicates}


def voice_breaches(profile: dict, duplicates: Sequence[str], *, pooled: bool, skip: Sequence[str] = ()) -> list[str]:

    if not profile.get("requests"):
        return []
    out = [f"earlier-turn exchange reused: {d}" for d in duplicates]
    for name, (side, limit) in VOICE_POOLED.items():
        got = profile.get(name)
        if got is None or name in skip or (not pooled and name not in VOICE_ABSOLUTE):
            continue
        if (side == "max" and got > limit) or (side == "min" and got < limit):
            out.append(f"{name} {got:g} ({'at most' if side == 'max' else 'at least'} {limit:g})")
    if not pooled and profile["requests"] >= SAME_ENDING_FROM and profile["top_ending_pct"] > 100 * SAME_ENDING_MAX:
        out.append(f"{profile['top_ending_pct']:g} % of the requests end on {profile['top_ending']!r} (at most half)")
    return out


B3_TEXT_KINDS = ("result", "free_text")
PAIR_ROWS = 3
B3_HESITATION_MIN = 0.5
B3_HESITATION_FROM = 2


CODE_NAME_TOKENS = frozenset({"ma", "code", "id"})


def code_like(name: str, description: str) -> bool:

    return bool(CODE_NAME_TOKENS & set(lints._name_tokens(name))) or bool(CODE_DESCRIPTION.search(description or ""))


def _rows_at(result: Any, path: str | None) -> list | None:

    node = result
    for part in (path or "").split("."):
        if part.isdigit():
            return node if isinstance(node, list) else None
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return None


def _said_in(value: Any, phrases: Iterable[str]) -> bool:

    v = norm(value)
    return bool(v) and any(v == norm(m) or (isinstance(value, str) and len(v) >= 4 and v in norm(m)) for m in phrases)


def reads_used_otherwise(pack: AuthoredPack, key: str) -> frozenset[int]:

    doc, family = pack.flows.get(key), pack.family
    try:
        plan = tables.plan_for(family.table, key, family.wave, family.topup)
    except (KeyError, ValueError, AttributeError):
        return frozenset()
    if doc is None or plan is None or not plan.topup or not doc.blueprint.calls:
        return frozenset()
    calls = doc.blueprint.calls
    if doc.flow == "PY3" and "payment_retry" in plan.rules and len(calls) == 4:
        checkout = next((t for app in pack.apps.values() for t in app.tools
                         if f"{app.app_id}.{t.name}" == calls[2].tool), None)
        basket_read = next((t for app in pack.apps.values() for t in app.tools
                            if f"{app.app_id}.{t.name}" == calls[0].tool), None)
        if (checkout is not None and checkout.effect.kind == "patch_all" and checkout.effect.payment
                and basket_read is not None and basket_read.effect.kind == "list"
                and calls[0].tool.partition(".")[0] == calls[2].tool.partition(".")[0]
                and basket_read.effect.collection == checkout.effect.collection):
            return frozenset({0})
    if "tell_found" in plan.rules and any(r.kind == "free_text" for c in calls[1:] for r in c.args.values()):
        return frozenset({0})
    if "pair_from_lookup" in plan.rules and doc.decided_by is not None and doc.decided_by.step == 0:
        return frozenset({0})


    if "chain3_recover" in plan.rules and doc.decided_by is not None and doc.decided_by.step == 0:
        return frozenset({0})
    return frozenset()


def b3_voice_breaches(requests: Sequence[str]) -> list[str]:

    n = len(requests)
    if n < B3_HESITATION_FROM:
        return []
    marked = sum(bool(OPENER.search(t.strip()) or PARTICLE.search(t)) for t in requests)
    if marked < B3_HESITATION_MIN * n:
        return [f"{marked} of {n} requests open with a hesitation word or hold a particle (at least half)"]
    return []


CHAIN3_WHY_WORDS = 6

CHAIN3_VOICE_FREE = ("ends_nhe_pct", "hesitation_or_particle_pct")
CHAIN3_ASK_FORMATS = ("date", "date-time")


def _app_letters(apps: Sequence[str]) -> str:

    seen: dict[str, str] = {}
    return "".join(seen.setdefault(a, "ABCDEFGH"[len(seen)]) for a in apps)


def _row_prefix(path: str | None) -> str | None:

    parts = (path or "").split(".")
    at = next((n for n, part in enumerate(parts) if part.isdigit()), None)
    return None if at is None else ".".join(parts[: at + 1])


def _id_like(p: Any) -> bool:

    plain = p.type == "string" and not p.enum and not p.format and not p.fuzzy
    return bool(p.x_ref_collection) or (plain and code_like(p.name, p.description))


def chain3_known_target(pack: AuthoredPack, doc: Any) -> tuple[str, str] | None:

    tools, calls = lints._flow_tools(doc, pack.apps), doc.blueprint.calls
    found = [
        (c.tool, n)
        for i, c in enumerate(calls)
        if c.tool in tools and tools[c.tool].kind == "write" and any(r.kind == "result" and r.step is not None and 0 <= r.step < i for r in c.args.values())
        for n, r in c.args.items()
        if r.kind == "history"
    ]
    return found[0] if len(found) == 1 else None


def closing_texts(pack: AuthoredPack, doc: Any) -> list[tuple[int, str, Any]]:

    tools, calls = lints._flow_tools(doc, pack.apps), doc.blueprint.calls
    if not calls or any(c.tool not in tools for c in calls) or tools[calls[-1].tool].kind != "write":
        return []
    if not any(tools[c.tool].kind == "read" for c in calls[:-1]):
        return []
    last = len(calls) - 1
    t_last = uses_t(doc) and known_tools.is_t_tool(calls[last].tool)
    return [
        (last, n, r)
        for n, r in calls[last].args.items()
        if (p := lints._param(tools[calls[last].tool], n)) is not None and p.fuzzy and (not t_last or known_tools.text_role(calls[last].tool, n) == "message")
    ]


B6_NAMES = 2


def _iso_time(value: Any) -> bool:
    m = lints._ISO_VALUE.fullmatch(value) if isinstance(value, str) else None
    return m is not None and m.group(4) is not None


def _profile(world: Any) -> dict:

    found = getattr(world, "user_profile", None)
    if found is None:
        found = (getattr(world, "context", None) or {}).get("user_profile")
    return found if isinstance(found, dict) else {}


def _instant(value: Any) -> Any:

    if not isinstance(value, str) or lints._ISO_VALUE.fullmatch(value.strip()) is None:
        return None
    return known_tools._instant(value.strip())


def _same_instant(a: Any, b: Any) -> bool:
    try:
        return a == b if (a.tzinfo is None) == (b.tzinfo is None) else a.date() == b.date() and a.time() == b.time()
    except AttributeError:
        return False


def _minutes(a: Any, b: Any) -> int | None:

    try:
        return round((a - b).total_seconds() / 60)
    except TypeError:
        return None


def _iso_leaves(obj: Any) -> list[tuple[str, Any]]:

    return [(v, t) for v in lints._leaves(obj) if (t := _instant(v)) is not None]


def _executed(session: dict | None, i: int, name: str) -> Any:
    calls = (session or {}).get("calls", ())
    args = calls[i].get("arguments") if i < len(calls) else None
    return args.get(name) if isinstance(args, dict) else None


def _carried(ref: Any, results: list | None) -> Any:

    from modules.datagen.sources.curriculum.blueprint import get_path

    if ref.kind != "free_text" or ref.step is None or not ref.path or results is None or not 0 <= ref.step < len(results):
        return None
    ok, value = get_path(results[ref.step], ref.path)
    return value if ok and not isinstance(value, (dict, list)) else None


def _acted_rows(bp: Any, results: list | None) -> list[tuple[int, dict]]:

    from modules.datagen.sources.curriculum.blueprint import get_path

    out, seen = [], set()
    for c in bp.calls:
        for r in c.args.values():
            prefix = lints.row_prefix(r.path) if r.step is not None else None
            if prefix is None or (r.step, prefix) in seen or results is None or not 0 <= r.step < len(results):
                continue
            seen.add((r.step, prefix))
            ok, row = get_path(results[r.step], prefix)
            if ok and isinstance(row, dict):
                out.append((r.step, row))
    return out


def _said_sentences(bp: Any) -> set[str]:

    return {r.translated_from for c in bp.calls for r in c.args.values() if r.kind == "free_text" and r.translated_from}


def _name_words(sentence: str) -> list[str]:

    return translation.proper_names(sentence)


def _name_masks(bp: Any, results: list | None) -> list[str]:

    family = [r for c, r in zip(bp.calls, results or []) if not known_tools.is_t_tool(c.tool)]
    said = _said_sentences(bp)
    texts = [m for m in bp.must_say if isinstance(m, str) and m not in said] + [v for v in lints._leaves(family) if isinstance(v, str)]
    names = {t for t in texts if any(ch.isupper() for ch in t) and _instant(t) is None}
    return sorted(names | {w for sentence in said for w in _name_words(sentence)}, key=len, reverse=True)


def _field_description(pack: Any, tool: str, path: str | None) -> str:

    field = (path or "").split(".")[-1]
    for spec in pack.apps.values():
        if spec.app_id != lints._app(tool):
            continue
        t = next((t for t in spec.tools if f"{spec.app_id}.{t.name}" == tool), None)
        coll = next((c for c in spec.collections if t is not None and c.name == t.effect.collection), None)
        f = next((f for f in (coll.fields if coll else ()) if f.name == field), None)
        return str(getattr(f, "description", "") or "")
    return ""


def _temporal(tools: dict, call: Any, name: str) -> bool:

    if known_tools.is_t_tool(call.tool):
        tp = known_tools.T_TOOLS[call.tool].params.get(name)
        return tp is not None and tp.kind in (known_tools.DATE_TIME, known_tools.DATE)
    p = lints._param(tools[call.tool], name) if call.tool in tools else None
    return p is not None and p.format in TEMPORAL_FORMATS


def _row_times(bp: Any, session: dict | None, results: list | None) -> bool:

    for i, c in enumerate(bp.calls):
        if not known_tools.is_t_tool(c.tool):
            continue
        for name, ref in c.args.items():
            tp = known_tools.T_TOOLS[c.tool].params.get(name)
            if tp is None:
                continue
            if tp.kind == known_tools.FREE_TEXT and _instant(_carried(ref, results)) is not None:
                return True
            if tp.kind == known_tools.DATE_TIME and ref.kind in ("result", "calc") and ref.step is not None:
                return True
    return False


def _session_dates(bp: Any, session: dict | None, results: list | None) -> list[Any]:

    found = [t for c in (session or {}).get("calls", ()) for _, t in _iso_leaves(c.get("arguments"))]
    found += [t for c in bp.calls for r in c.args.values() if (t := _instant(_carried(r, results))) is not None]
    found += [t for _, row in _acted_rows(bp, results) for _, t in _iso_leaves(row)]
    found += [t for c in bp.calls for r in c.args.values() if r.kind == "calc" and (m := lints._ISO_VALUE.search(str(r.expr or ""))) and (t := _instant(m.group(0))) is not None]
    return found


def _says_english(text: Any) -> bool:

    return norm(translation.ENGLISH_WORDS_ASKED) in norm(text)


def is_translation(pack: Any, key: str, index: int, name: str, ref: Any) -> bool:

    doc = pack.flows.get(key)
    if doc is None or plan_text_lang(pack, key) != "en" or not ref.translated_from or ref.kind != "free_text":
        return False
    if tables.B6_KINDS.get(key) not in ("m1", "m4", "m5", "m6") or index != len(doc.blueprint.calls) - 1:
        return False
    tool = doc.blueprint.calls[index].tool
    prop = known_tools.catalog_tools().get(tool, {}).get("parameters", {}).get("properties", {}).get(name, {})
    return known_tools.text_role(tool, name) == "message" and prop.get("x-match") == "fuzzy"


def translated_texts(bp: Any) -> list[tuple[int, Any, str, Any]]:

    return [
        (i, c, n, r)
        for i, c in enumerate(bp.calls)
        if known_tools.is_t_tool(c.tool)
        for n, r in c.args.items()
        if r.kind == "free_text" and r.translated_from and known_tools.text_role(c.tool, n) == "message"
    ]


def _names_field(text: str, description: str, value: Any) -> bool:

    m = lints._ISO_VALUE.fullmatch(str(value)) if isinstance(value, str) else None
    words = (FIELD_WORDS_TIME if m.group(4) is not None else FIELD_WORDS_DATE) if m is not None else ()
    if any(lints.contains_term(text, w) for w in words):
        return True
    head = norm(description).split()
    return bool(head) and lints.contains_term(text, " ".join(head[:2]))


B7_READ_ONLY = ("asks_not_orders", "puts_off")
B7_MAX_READS = 2
B7_STEP_WORDS = 2


B7_DIGIT_RUN = re.compile(rf"(?<!\w)(?:{'|'.join(_DIGITS)})(?:\s+(?:{'|'.join(_DIGITS)})){{6,}}(?!\w)")


B7_OTHER_PARTY_NAME = frozenset({"approve", "approval", "accept", "reject", "decline", "review", "grant", "verify", "moderate", "duyet"})


def _as_dict(spec: Any) -> dict:
    return spec if isinstance(spec, dict) else spec.model_dump(mode="json")


def _const_value(src: Any) -> tuple[bool, Any]:

    if not isinstance(src, str) or not src.startswith("@const:"):
        return False, None
    text = src[len("@const:") :]
    try:
        return True, json.loads(text)
    except ValueError:
        return True, text


def unsayable_param(p: dict) -> str | None:

    kind = p.get("items_type") if p.get("type") == "array" else p.get("type")
    if kind != "string" or p.get("enum") or p.get("format") or _row_value_param(p):
        return None
    text = f"{p['name'].replace('_', ' ')} {p.get('description') or ''}"
    return "phone" if _PHONE.search(text) else "e-mail" if B7_EMAIL.search(text) else None


def b7_context_values(profile: dict, kind: str) -> list[Any]:

    pattern = _PHONE if kind == "phone" else B7_EMAIL
    return [v for k, v in profile.items() if pattern.search(k.replace("_", " ")) and v]


def b7_value_source(write: Any, param: str) -> tuple[str | None, str]:

    effect = _as_dict(write).get("effect") or {}
    coll = effect.get("booking_collection") if effect.get("kind") == "book" else effect.get("collection")
    field = next((f for f, src in (effect.get("field_map") or {}).items() if src == param), param)
    return coll, field


def _row_value_param(p: dict) -> bool:

    plain = p.get("type") == "string" and not p.get("enum") and not p.get("format") and not p.get("fuzzy")
    return bool(p.get("x_ref_collection")) or (plain and code_like(p["name"], p.get("description") or ""))


def pair_step_words(first: Any, second: Any) -> list[str]:

    text = f"{_b7_tool_text(first)} {_b7_tool_text(second)}"
    head = _b7_first_action(_as_dict(first).get("description") or "")
    action = [head] if head and not lints.contains_term(_b7_tool_text(second), head) else []
    return list(dict.fromkeys([*(w for w in B7_STEP_VOCAB if lints.contains_term(text, w)), *action, *B7_COMMIT_WORDS]))


def _b7_tool_text(tool: Any) -> str:
    spec = _as_dict(tool)
    return " ".join(lints._name_tokens(spec["name"])) + " " + (spec.get("description") or "")


def _b7_first_action(text: str) -> str:

    low = norm(text)
    known = [v for v in B7_ORDER_VERBS if re.match(rf"{re.escape(v)}(?!\w)", low)]
    return max(known, key=len) if known else next(iter(re.findall(r"\w+", low)), "")


def _acts_on(tool: Any) -> set[str]:

    e = tool.effect
    out = {e.collection} | ({e.booking_collection} if e.kind == "book" else set())
    return out | {p.x_ref_collection for p in tool.params if p.x_ref_collection}


def _said_values(bp: Any) -> list[str]:

    calls = [*bp.calls, *(c for turn in bp.history for c in turn.tool_calls)]
    lits = {norm(r.literal) for c in calls for r in c.args.values() if isinstance(r.literal, str) and len(r.literal.split()) >= 2}
    return sorted(lits, key=len, reverse=True)
