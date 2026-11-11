from pathlib import Path
from typing import Literal
from pydantic import JsonValue
from modules.datagen.contracts.core import Contract
from modules.datagen.contracts.core import Digest
from modules.datagen.contracts.core import Nonempty
from modules.datagen.contracts.core import canonical_bytes
from modules.datagen.contracts.core import canonical_hash


class CandidateHandoffManifest(Contract):
    schema_version: Literal["3"]
    stage: Literal["candidate"]
    run_id: Nonempty
    recipe_hash: Digest
    policy_hash: Digest
    candidate_sha256: Digest
    audit: dict[str, JsonValue]


class CandidateConsumerReceipt(Contract):
    schema_version: Literal["3"] = "3"
    scope: Literal["candidate_only"] = "candidate_only"
    run_id: Nonempty
    manifest_hash: Digest
    recipe_hash: Digest
    policy_hash: Digest
    candidate_sha256: Digest
    candidate_count: int
    selected_candidate_ids: tuple[Nonempty, ...]


def read_candidate_handoff(root):

    from modules.datagen.runtime.storage.archive import RunArchive
    from modules.datagen.contracts.jobs import JobRunPlan
    from modules.datagen.contracts.jobs import JobCandidateRecord
    from modules.datagen.contracts.job_runtime import CandidateDispositionRecord

    root = Path(root)
    archive = RunArchive(root)
    if not isinstance(archive.plan, JobRunPlan):
        raise ValueError("candidate consumer requires job archive")
    raw = (root / "candidate-manifest.json").read_bytes()
    manifest = CandidateHandoffManifest.model_validate_json(raw)
    if canonical_bytes(manifest) + b"\n" != raw:
        raise ValueError("candidate manifest must be exact canonical bytes")
    candidate_bytes = (root / "candidates.jsonl").read_bytes()
    audit = archive.audit()
    if (
        manifest.run_id != archive.plan.run_id
        or manifest.recipe_hash != archive.plan.recipe.digest()
        or manifest.policy_hash != archive.plan.policy.digest()
        or manifest.candidate_sha256 != canonical_hash(candidate_bytes)
        or manifest.audit != audit
    ):
        raise ValueError(
            "consumer candidate manifest differs from authoritative archive"
        )
    return CandidateConsumerReceipt(
        run_id=manifest.run_id,
        manifest_hash=canonical_hash(raw),
        recipe_hash=manifest.recipe_hash,
        policy_hash=manifest.policy_hash,
        candidate_sha256=manifest.candidate_sha256,
        candidate_count=sum(
            isinstance(row, JobCandidateRecord) for row in archive.records
        ),
        selected_candidate_ids=tuple(
            identity
            for row in archive.records
            if isinstance(row, CandidateDispositionRecord)
            for identity in row.selected_candidate_ids
        ),
    )
