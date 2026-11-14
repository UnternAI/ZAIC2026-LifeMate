from __future__ import annotations

import copy
import dataclasses

from modules.datagen.contracts.episodes.work import CaseSpec
from modules.datagen.world.rename import RenameMap
from modules.datagen.sft.episodes import ExportError
from modules.datagen.contracts.native import canonical_hash


def one_sided(case: CaseSpec) -> bool:
    return (
        case.kind == "c3"
        and case.env.kind == "alias"
        and bool(case.tags & {"c3_side:write_side", "c3_side:read_side"})
    )


def shown_gold_label(
    case: CaseSpec, rmap: RenameMap, results: list[dict], final_state: dict
) -> dict:

    calls = []
    shown_results = copy.deepcopy(results)
    for call, result in zip(case.gold.calls, shown_results, strict=True):
        name, args = rmap.to_shown_call(call["name"], call.get("arguments") or {})
        calls.append({"name": name, "arguments": args})
        if isinstance(result, dict):
            for key in ("error", "message"):
                if isinstance(result.get(key), str):
                    result[key] = rmap.shown_text(result[key], call["name"])
    return {
        "tool_calls": calls,
        "tool_results": shown_results,
        "final_state": {
            rmap.apps.get(app, app): copy.deepcopy(state)
            for app, state in final_state.items()
        },
    }


def solver_session(case: CaseSpec, rollout: dict, plan_id: str, track: str) -> dict:

    return case.public.to_item() | {
        "label": {
            "tool_calls": copy.deepcopy(rollout["env_calls"]),
            "tool_results": [
                copy.deepcopy(t["result"])
                for t in rollout["turns"]
                if t.get("result") is not None
            ],
        },
        "_meta": {"source": "c3", "plan_id": plan_id, "track": track} | source_provenance(case),
    }


def shown_initial_entry(case: CaseSpec, rmap: RenameMap, initial: dict) -> dict:

    meta = copy.deepcopy(initial["_meta"])
    meta["source_question_id"] = meta.get("question_id", case.env.train_id)
    meta["question_id"] = case.case_id
    meta["tools"] = [rmap.tools.get(t, t) for t in meta.get("tools", [])]
    return {"_meta": meta, **{
        rmap.apps.get(a, a): copy.deepcopy(s) for a, s in initial.items() if a != "_meta"
    }}


def source_speech(case: CaseSpec) -> dict[str, str]:

    from modules.datagen.sources.asr_variants_packet import check_block

    keys = [case.public.utterance.audio, *(
        t["audio"] for t in case.public.history if t.get("role") == "user"
    )]
    try:
        texts = case.public.texts("asr")
        if set(texts) != set(keys):
            raise ValueError("missing user audio")
        for block in texts.values():
            check_block(block)
    except (ValueError, TypeError, IndexError) as exc:
        raise ExportError("c3:incomplete_source_speech; supply a trusted TRAIN/RC3 agree_or_dual_v1 cache") from exc
    return texts


def source_provenance(case: CaseSpec) -> dict:
    speech = source_speech(case)
    return {
        "source_train_ids": list(case.lineage.source_ids),
        "source_train_id": case.env.train_id,
        "source_audio_paths": sorted(speech),
        "source_speech_sha256": canonical_hash(speech),
    }


def source_ordered_public(case: CaseSpec, rmap: RenameMap, sample: dict, catalog: dict):

    from modules.datagen.sources.synthetic.renamed import shown_context, shown_history

    if not one_sided(case) or sample["id"] != case.env.train_id:
        raise ExportError("C3 source-order identity mismatch")
    context = copy.deepcopy(sample["context"])
    context["installed_apps"] = {
        a: v for a, v in context["installed_apps"].items() if a in case.env.installed
    }
    context = shown_context(context, rmap)
    history = shown_history(tuple(sample["history"]), rmap, project_text=True)
    template = rmap.shown_catalog({"apps": [a for a in catalog["apps"]
                                          if a["id"] in {*case.env.installed, "sys"}]})
    by_id = {a["id"]: a for a in template["apps"]}
    template["apps"] = [by_id[a["id"]] for a in case.public.catalog["apps"]]

    def ordered_like(prototype, captured):
        if isinstance(prototype, dict) and isinstance(captured, dict):
            keys = [k for k in prototype if k in captured] + [k for k in captured if k not in prototype]
            return {k: ordered_like(prototype.get(k), captured[k]) for k in keys}
        if isinstance(prototype, list) and isinstance(captured, list) and len(prototype) == len(captured):
            return [ordered_like(p, v) for p, v in zip(prototype, captured)]
        return copy.deepcopy(captured)

    shown_catalog = ordered_like(template, case.public.catalog)
    if (canonical_hash(context) != canonical_hash(case.public.context)
            or canonical_hash(history) != canonical_hash(case.public.history)
            or canonical_hash(shown_catalog) != canonical_hash(case.public.catalog)):
        raise ExportError("C3 source-order restoration would change a value")
    return dataclasses.replace(case.public, context=context, history=history, catalog=shown_catalog)
