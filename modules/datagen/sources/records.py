from __future__ import annotations
from dataclasses import dataclass
from dataclasses import replace
from difflib import SequenceMatcher
from typing import Literal
from typing import Protocol
from modules.datagen.contracts.core import ArtifactRef
from modules.datagen.contracts.core import CaseVersion
from modules.datagen.contracts.core import Contract
from modules.datagen.contracts.core import Digest
from modules.datagen.contracts.core import canonical_bytes
from modules.datagen.contracts.core import canonical_hash
from modules.datagen.checks.engine import ExternalProof
from modules.datagen.checks.engine import strict_json
from modules.datagen.sources.lineage import SplitManifest
from modules.datagen.sources.lineage import freeze_sources


class SourceManifest(Contract):
    entries: tuple[SourceEntry, ...]
    split_hash: Digest

    @property
    def digest(self):
        return canonical_hash(self)


class Extractor(Protocol):


    identity: str

    def extract(
        self, raw: bytes, entry: SourceEntry, case: CaseVersion, ledger
    ) -> dict: ...


class InventedSourceExtractor:
    identity = "invented.canonical_source_payload.v1"


def authenticated_source_payload(rebuilt, case, pin, ledger):

    from modules.datagen.runtime.storage.ledger import HistoricalEvidence
    from modules.datagen.runtime.rendering.renderer import HistoryProjectionProof
    from modules.datagen.runtime.rendering.renderer import verify_catalog
    from modules.datagen.runtime.rendering.renderer import verify_history
    from modules.datagen.runtime.rendering.renderer import native_bytes
    from modules.datagen.runtime.rendering.renderer import _catalog_sequence

    bound = pin is not None and (
        ledger is pin.ledger
        or (type(ledger) is HistoricalEvidence and ledger.is_bound_to(pin.ledger))
    )
    if not bound:
        raise ValueError("source requires the same frozen renderer/ledger")
    pin = replace(pin, ledger=ledger)
    pin.verify_pin()
    _catalog_sequence(rebuilt, rebuilt.catalog, source_order=True)
    verify_catalog(case, ledger)
    if ledger.read_artifact(case.catalog_order_ref) != native_bytes(rebuilt.catalog):
        raise ValueError("ordered catalog differs from actual source")
    retained = verify_history(case, pin)
    if rebuilt.history:
        if len(case.history_projection_refs) != 1:
            raise ValueError("source original history evidence required")
        proof = HistoryProjectionProof.model_validate(
            strict_json(ledger.read_artifact(case.history_projection_refs[0]))
        )
        if (
            proof.original_history_text_ref is None
            or ledger.read_artifact(proof.original_history_text_ref)
            != native_bytes(rebuilt.history)
            or ledger.read_artifact(proof.original_history_ref)
            != canonical_bytes(rebuilt.history)
        ):
            raise ValueError("ordered original history differs from actual source")
    elif case.history or case.history_projection_refs:
        raise ValueError("unexpected source history evidence")
    return source_payload(rebuilt.model_copy(update={"history": retained}))


def capture_invented_source(case, pin):

    from modules.datagen.runtime.rendering.renderer import require_unpersisted
    from modules.datagen.runtime.rendering.renderer import native_bytes
    from modules.datagen.runtime.rendering.renderer import _catalog_sequence
    from modules.datagen.runtime.rendering.renderer import _history_results

    case = CaseVersion.model_validate(case.model_dump(mode="python"))
    pin.verify_pin()
    require_unpersisted(case, pin)
    if (
        case.source_kind != "invented"
        or case.catalog_order_ref is not None
        or case.history_projection_refs
    ):
        raise ValueError("unprepared invented source required")
    _catalog_sequence(case, case.catalog, source_order=True)
    if any(isinstance(result, str) for _, _, result in _history_results(case.history)):
        raise ValueError("unprepared original history required")
    return pin.ledger.put_artifact(native_bytes(source_payload(case)))


class OrderedInventedSourceExtractor:
    identity = "invented.ordered_source_payload.v2"

    def __init__(self, *, renderer_pin):
        self.renderer_pin = renderer_pin


@dataclass(frozen=True)
class SourceProofPort:
    manifest: SourceManifest
    manifest_ref: ArtifactRef
    split: SplitManifest
    extractors: tuple[Extractor, ...] = (InventedSourceExtractor(),)


class ASRRecord(Contract):
    source_id: str
    source_artifact: ArtifactRef
    audio_artifact: ArtifactRef
    main_ref: ArtifactRef
    alternate_ref: ArtifactRef
    diff_ref: ArtifactRef
    alignment_ref: ArtifactRef
    visible_request_hash: Digest
    pipeline_hash: Digest


class ASRMechanism(Protocol):


    identity: str

    def verify_alignment(
        self,
        record: ASRRecord,
        case,
        *,
        source: bytes,
        audio: bytes,
        alignment: bytes,
        main: str,
        alternate: str,
    ) -> bool: ...
    def render_visible(self, main: str, alternate: str, diff: list) -> str: ...


class RecoverabilityMechanism(Protocol):


    identity: str

    def verify(
        self, case, attempt, criteria, record, ledger
    ) -> tuple[str, tuple[ArtifactRef, ...]]: ...


def asr_diff(main: str, alternate: str):

    return [
        {
            "main_start": a,
            "main_end": b,
            "alternate_start": c,
            "alternate_end": d,
            "main": main[a:b],
            "alternate": alternate[c:d],
        }
        for tag, a, b, c, d in SequenceMatcher(
            a=main, b=alternate, autojunk=False
        ).get_opcodes()
        if tag != "equal"
    ]


@dataclass(frozen=True)
class ASRProofPort:
    records: tuple[ASRRecord, ...]
    alignment_mechanism: ASRMechanism | None = None
    recoverability_mechanism: RecoverabilityMechanism | None = None
    source_proof: SourceProofPort | None = None


class InventedTwinSourceBundle(Contract):


    schema_version: Literal["1"]
    pair_id: str
    act_slot: str
    ask_slot: str
    source_ids: tuple[str, ...]
    permitted_world_paths: tuple[str, ...]
    act_payload: str
    ask_payload: str


class OrderedInventedTwinSourceExtractor:
    identity = "invented.ordered_twin_source_bundle.v1"

    def __init__(self, *, renderer_pin):
        self.renderer_pin = renderer_pin
