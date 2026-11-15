from __future__ import annotations

import hashlib
import json
import re
import tempfile
from collections import Counter
from collections import defaultdict
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import Any
from typing import Sequence

from modules.datagen.contracts.episodes.work import ASK_TOOL
from modules.datagen.contracts.episodes.work import CaseSpec
from modules.datagen.runtime.paths import RunDir
from modules.datagen.runtime.paths import run_layout
from modules.datagen.runtime.storage.episode_store.blobs import BlobStore
from modules.datagen.sft.episodes import Admission
from modules.datagen.sft.episodes import ExportError
from modules.datagen.sft.episodes import last_by
from modules.datagen.sft.episodes import load_accepted
from modules.datagen.sft.episodes import read_jsonl
from modules.datagen.sft.episodes import sql
from modules.datagen.sft.episodes import write_jsonl
from modules.datagen.sft.episodes import write_text
from modules.datagen.sources.base import load_case
from modules.datagen.world.state import WorldSpec
from modules.datagen.sft.episodes.renamed import one_sided, shown_gold_label, shown_initial_entry, source_speech, source_provenance

RECORD = "authored_candidate_export.v1"
SET_NAME = re.compile(r"^[a-z][a-z0-9_]{0,63}$")

SLOT_REF = re.compile(r"^(?P<family>[a-z][a-z0-9_]{2,40})\.(?P<slot>w[0-3]\.b(?:4[01]|3\d|[12]\d|\d))$")
TRACKS = ("text", "asr")
SYS_APP = "sys"


class SplitError(ExportError):
    ...


def _guard(path: Path) -> Path:

    if any(part.endswith("_environment") for part in Path(path).parts):
        raise SplitError(f"{path}: a path with an `_environment` part is never written")
    return Path(path)


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def gold_replay(
    rt: Any, case: CaseSpec, world: WorldSpec
) -> tuple[list[dict], list[dict], dict, str]:

    env = rt.synth_env(case.case_id, world, case.env.installed)
    before = env.get_state()
    results = [env.call(c["name"], c.get("arguments") or {}) for c in case.gold.calls]
    rejected = [
        c["name"]
        for c, r in zip(case.gold.calls, results)
        if isinstance(r, dict) and r.get("ok") is False
    ]
    if rejected:
        raise SplitError(f"{case.case_id}: gold call(s) rejected on replay: {rejected}")
    got = env.get_state_hash()
    if got != case.gold.final_hash:
        raise SplitError(
            f"{case.case_id}: gold replay hash {got[:12]} differs from the stored gold hash "
            f"{case.gold.final_hash[:12]}"
        )
    after = env.get_state()
    changed = {app: after[app] for app in sorted(after) if after[app] != before.get(app)}
    return env.get_tool_calls(), results, changed, got


def tag_value(tags: Sequence[str] | frozenset[str], prefix: str) -> str | None:

    return next(
        (t.split(":", 1)[1] for t in sorted(tags) if t.startswith(prefix + ":")), None
    )


def gold_apps(case: CaseSpec) -> list[str]:

    apps = {c["name"].split(".", 1)[0] for c in case.gold.calls if c["name"] != ASK_TOOL}
    for c in case.gold.calls:
        tool = (c.get("arguments") or {}).get("tool_name") if c["name"] == ASK_TOOL else None
        if isinstance(tool, str) and "." in tool:
            apps.add(tool.split(".", 1)[0])
    if case.gold.ask_target:
        apps.add(case.gold.ask_target[0].split(".", 1)[0])
    apps.discard(SYS_APP)
    return sorted(apps)


def slot_parts(source_ref: str | None, case: CaseSpec) -> tuple[str | None, str | None]:

    m = SLOT_REF.match(source_ref or "")
    if m:
        return m["family"], m["slot"]
    return case.lineage.app_family, None


@dataclass
class _Split:


    name: str
    items: dict[str, dict] = field(default_factory=dict)
    worlds: dict[str, dict] = field(default_factory=dict)
    asr: dict[str, str] = field(default_factory=dict)
    apps: dict[str, dict] = field(default_factory=dict)
    projected_sys: dict | None = None

    def add_app(self, entry: dict) -> None:
        if entry["id"] == SYS_APP:
            if self.projected_sys is not None and self.projected_sys != entry:
                raise SplitError("sys has two different projected catalog entries")
            self.projected_sys = entry
            return
        old = self.apps.get(entry["id"])
        if old is not None and old != entry:
            raise SplitError(f"app {entry['id']}: two different catalog entries")
        self.apps[entry["id"]] = entry

    def add_asr(self, audio: str, text: str) -> None:
        if self.asr.get(audio, text) != text:
            raise SplitError(f"{audio}: two different <user_speech> blocks")
        self.asr[audio] = text

    def counts(self) -> dict:
        metas = [i["_meta"] for i in self.items.values()]
        return {
            "sessions": len(metas),
            "apps": len(self.apps),
            "asr_blocks": len(self.asr),
            "by_behaviour": dict(sorted(Counter(m["behaviour"] for m in metas).items())),
            "by_family": dict(sorted(Counter(str(m["family"]) for m in metas).items())),
            "by_flow": dict(sorted(Counter(str(m["flow"]) for m in metas).items())),
            "multi_app": sum(bool(m["multi_app"]) for m in metas),
        }


def _add_case(
    rt: Any,
    run: RunDir,
    target: _Split,
    case: CaseSpec,
    world: WorldSpec,
    meta: dict,
) -> None:
    calls, results, changed, digest = gold_replay(rt, case, world)
    multi = gold_apps(case)
    target.items[case.case_id] = case.public.to_item() | {
        "label": {"tool_calls": calls, "tool_results": results, "final_state": changed},
        "_meta": meta | {"apps": multi, "multi_app": len(multi) > 1, "gold_state_hash": digest},
    }
    tools = [
        t["name"]
        for a in rt.catalog_for(case.env.installed)["apps"]
        if a["id"] != SYS_APP
        for t in a["tools"]
    ]
    target.worlds[case.case_id] = {
        "id": case.case_id,
        "entry": world.entry(case.env.installed, tools),
    }
    if case.public.utterance.block is not None:
        for audio, text in sorted(case.public.texts("asr").items()):
            target.add_asr(audio, text)
    for entry in _catalog_entries(rt, run, case.env.installed):
        target.add_app(entry)


def _add_renamed_case(rt: Any, run: RunDir, target: _Split, case: CaseSpec, meta: dict) -> None:

    from modules.datagen.sources.base import train_samples
    from modules.datagen.world.rename import RenameMap
    from modules.datagen.sft.episodes.c3_compatibility import require_compatible

    speech = source_speech(case)
    require_compatible(target.apps | ({SYS_APP: target.projected_sys} if target.projected_sys is not None else {}), case.public.catalog)
    env = rt.train_env(case.env.train_id)
    initial = env.export_initial_entry()
    results = []
    for call in case.gold.calls:
        args = call.get("arguments") or {}
        if not env.validate(call["name"], args)["ok"]:
            raise SplitError("C3 gold schema rejected on replay")
        result = env.call(call["name"], args)
        if isinstance(result, dict) and result.get("ok") is False:
            raise SplitError("C3 gold call rejected on replay")
        results.append(result)
    if env.get_state_hash() != case.gold.final_hash:
        raise SplitError("C3 gold replay hash differs from stored gold hash")
    rmap = RenameMap(**BlobStore(run.blobs).get_json(case.env.rename_sha))
    final = train_samples()[case.env.train_id]["label"].get("final_state", {})
    label = shown_gold_label(case, rmap, results, final)
    apps = sorted({rmap.apps.get(a, a) for a in gold_apps(case)})
    target.items[case.case_id] = case.public.to_item() | {
        "label": label,
        "_meta": meta | {"apps": apps, "multi_app": len(apps) > 1,
                         "gold_state_hash": case.gold.final_hash, "requires_original_train": True}
                         | source_provenance(case),
    }
    target.worlds[case.case_id] = {"id": case.case_id, "entry": shown_initial_entry(case, rmap, initial)}
    for entry in case.public.catalog["apps"]:
        target.add_app(entry)
    for audio, text in sorted(speech.items()):
        target.add_asr(audio, text)


CASE_OF_AUDIO = re.compile(r"(lmgen-[a-z0-9]+-[0-9a-f]+-[a-z]+\d+)")


def _merge_by_key(rows: list[dict], key: Any, what: str) -> list[dict]:

    out: dict[Any, dict] = {}
    for r in rows:
        k = key(r)
        if k in out:
            raise SplitError(f"{what} {k} is exported by two runs")
        out[k] = r
    return [out[k] for k in sorted(out)]


def _trainer_source(meta: dict) -> str:

    source = str(meta.get("source") or "unknown")
    return "synthetic" if source.endswith("synth") else source


ROLE_SUFFIX = re.compile(r"-[a-z]+\d+$")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
