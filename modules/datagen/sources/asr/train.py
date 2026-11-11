from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from dataclasses import replace
import json
import re
from typing import Protocol

from modules.datagen.checks.engine import ArgumentBinding
from modules.datagen.checks.engine import CriteriaRegistry
from modules.datagen.checks.engine import GateCriteria
from modules.datagen.checks.engine import ResultCollection
from modules.datagen.checks.engine import ToolSemantics
from modules.datagen.checks.engine import strict_json
from modules.datagen.sources.lineage import freeze_sources
from modules.datagen.contracts.core import ArtifactRef
from modules.datagen.contracts.core import CaseVersion
from modules.datagen.contracts.core import Contract
from modules.datagen.contracts.core import Digest
from modules.datagen.contracts.core import IntentContract
from modules.datagen.contracts.core import ToolCall
from modules.datagen.contracts.core import Nonempty
from modules.datagen.contracts.core import canonical_bytes
from modules.datagen.contracts.core import canonical_hash
from modules.datagen.sources.records import ASRRecord
from modules.datagen.sources.records import SourceEntry
from modules.datagen.sources.records import asr_diff
from modules.datagen.sources.records import source_payload


def _jsonl(raw):
    return tuple(strict_json(line) for line in raw.splitlines() if line.strip())


def _one(rows, key, value):
    selected = [row for row in rows if row.get(key) == value]
    if len(selected) != 1:
        raise ValueError("exactly one source row required")
    return selected[0]


def parse_speech(text: str) -> tuple[str, str, str]:

    if not isinstance(text, str):
        raise ValueError("exact packaged noisy speech wrapper required")
    current = re.fullmatch(
        r"<user_speech>\nmain: ([^\n<>]+)(?:\nalt_whisper: ([^\n<>]+))?\ndiff: ([^\n<>]+)\n</user_speech>",
        text,
    )
    if current:
        return current.group(1), current.group(2) or "", current.group(3)
    history = re.fullmatch(
        r'<user_speech turn="history">\nmain: ([^\n<>]+)\ndiff: ([^\n<>]+)\n</user_speech>',
        text,
    )
    if history:
        return history.group(1), "", history.group(2)
    raise ValueError("exact packaged noisy speech wrapper required")


def _cache_map(cache_rows):
    result = {}
    for row in cache_rows:
        if set(row) != {"audio", "text"} or row["audio"] in result:
            raise ValueError("unique exact audio/text cache rows required")
        parse_speech(row["text"])
        result[row["audio"]] = row["text"]
    return result


def user_audio_paths(row):
    return tuple(
        h["audio"] for h in row.get("history", ()) if h.get("role") == "user"
    ) + (row["audio"],)


def _visible_history(row, texts):
    history = []
    for original in row.get("history", ()):
        turn = deepcopy(original)
        if turn.get("role") == "user":
            noisy = texts[turn["audio"]]


            for key in ("audio_text", "text", "content"):
                if key in turn:
                    turn[key] = noisy
            if not any(k in turn for k in ("audio_text", "text", "content")):
                turn["audio_text"] = noisy
        elif turn.get("role") == "assistant":


            pass
        else:
            raise ValueError("unsupported historical role")
        history.append(turn)
    return tuple(history)


def _visible_catalog(catalog, installed):

    declarations = {}
    apps = set()
    for app in catalog["apps"]:
        owner = app["id"]
        if not isinstance(owner, str) or not owner or owner in apps:
            raise ValueError("unique source catalog app required")
        apps.add(owner)
        info = {key: deepcopy(value) for key, value in app.items() if key != "tools"}
        for tool in app["tools"]:
            name = tool["name"]
            if not isinstance(name, str) or not name or name in declarations:
                raise ValueError("unique source catalog tool required")

            declarations[name] = (owner, {**deepcopy(tool), "app_info": deepcopy(info)})
    allowed = []
    if not isinstance(installed, dict):
        raise ValueError("native installed app declarations required")
    for owner, app in installed.items():
        if (
            owner not in apps
            or not isinstance(app, dict)
            or not isinstance(app.get("tools"), list)
        ):
            raise ValueError("known installed app and declared tool list required")
        allowed.extend((owner, name) for name in app["tools"])
    allowed.append(("sys", "sys.ask_missing_info"))
    visible = []
    seen = set()
    for owner, name in allowed:
        if not isinstance(name, str) or name in seen:
            raise ValueError("unique allowed tool names required")
        seen.add(name)
        declaration = declarations.get(name)
        if declaration is None or declaration[0] != owner:
            raise ValueError("allowed tool absent or declared under wrong app")
        visible.append(declaration[1])
    system = visible[-1]
    schema = system.get("parameters")
    props = schema.get("properties") if isinstance(schema, dict) else None
    tool_name = props.get("tool_name") if isinstance(props, dict) else None
    params = props.get("params") if isinstance(props, dict) else None
    items = params.get("items") if isinstance(params, dict) else None
    if (
        system.get("kind") != "meta"
        or not isinstance(schema, dict)
        or schema.get("type") != "object"
        or not isinstance(tool_name, dict)
        or tool_name.get("type") != "string"
        or not isinstance(params, dict)
        or params.get("type") != "array"
        or not isinstance(items, dict)
        or items.get("type") != "string"
        or not isinstance(schema.get("required"), list)
        or not all(key in schema["required"] for key in ("tool_name", "params"))
    ):
        raise ValueError("native sys.ask_missing_info meta declaration required")
    return tuple(visible)


class TrainSourceBundle(Contract):
    source_id: str
    train_artifact: ArtifactRef
    cache_artifact: ArtifactRef
    catalog_artifact: ArtifactRef
    original_sft_artifact: ArtifactRef | None = None
    row_hash: Digest
    official_snapshot: ArtifactRef | None = None


def capture_source_bundle(
    ledger,
    *,
    train_bytes,
    cache_bytes,
    catalog_bytes,
    source_id,
    original_sft_bytes=None,
    official_state=None,
):
    row = _one(_jsonl(train_bytes), "id", source_id)
    if official_state is not None:
        if type(official_state) is not OfficialTrainStateBinding:
            raise ValueError("code-owned captured official state binding required")
        official_state.verify(source_id, official_state.snapshot_ref, ledger)
    return TrainSourceBundle(
        source_id=source_id,
        train_artifact=ledger.put_artifact(train_bytes),
        cache_artifact=ledger.put_artifact(cache_bytes),
        catalog_artifact=ledger.put_artifact(catalog_bytes),
        original_sft_artifact=ledger.put_artifact(original_sft_bytes)
        if original_sft_bytes is not None
        else None,
        row_hash=canonical_hash(row),
        official_snapshot=official_state.snapshot_ref
        if official_state is not None
        else None,
    )


class OfficialTrainSnapshot(Contract):
    source_id: Nonempty
    state_ref: ArtifactRef
    api_receipt_ref: ArtifactRef
    environment_id: Nonempty
    producer_identity: Nonempty


class OfficialTrainStatePort(Protocol):


    identity: str

    def get_snapshot(self, source_id: str, ledger) -> OfficialTrainSnapshot: ...
    def verify_snapshot(
        self, snapshot: OfficialTrainSnapshot, *, state: bytes, api_receipt: bytes
    ) -> bool:

        ...


@dataclass(frozen=True)
class OfficialTrainStateBinding:


    owner: OfficialTrainStatePort
    snapshot: OfficialTrainSnapshot
    snapshot_ref: ArtifactRef


def freeze_train_sources(rows, exclusions, lineage_edges=()):

    edges = list(lineage_edges)
    seen = {}
    for row in rows:
        keys = [("audio", a) for a in user_audio_paths(row)]
        keys.append(
            (
                "exact_clean_history",
                canonical_hash(
                    {"request": row["audio_text"], "history": row.get("history", ())}
                ),
            )
        )
        for key in keys:
            if key in seen:
                edges.append((row["id"], seen[key]))
            else:
                seen[key] = row["id"]
    return freeze_sources((row["id"] for row in rows), exclusions, edges)


def criteria_registry(criteria):
    by_catalog = {}
    for member in criteria:
        previous = by_catalog.setdefault(member.catalog_hash, member)
        if previous != member:
            raise ValueError("conflicting criteria for exact same catalog")
    return CriteriaRegistry(criteria=tuple(by_catalog[k] for k in sorted(by_catalog)))


class CrossfitAlignmentVerifier(Protocol):


    def verify(
        self, record, case, *, source, audio, alignment, main, alternate
    ) -> bool: ...


def capture_asr_record(
    ledger, *, case, source_artifact, audio_bytes, cache_row, alignment_bytes
):
    main, alternate, _ = parse_speech(cache_row["text"])
    if cache_row["text"] != case.request:
        raise ValueError("cache/source request mismatch")
    return ASRRecord(
        source_id=case.source_ids[0],
        source_artifact=source_artifact,
        audio_artifact=ledger.put_artifact(audio_bytes),
        main_ref=ledger.put_artifact(main.encode()),
        alternate_ref=ledger.put_artifact(alternate.encode()),
        diff_ref=ledger.put_artifact(canonical_bytes(asr_diff(main, alternate))),
        alignment_ref=ledger.put_artifact(alignment_bytes),
        visible_request_hash=canonical_hash(case.request),
        pipeline_hash=canonical_hash(TrainASRAlignmentMechanism.identity),
    )
