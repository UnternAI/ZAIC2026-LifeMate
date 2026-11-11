from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Literal

from pydantic import Field, TypeAdapter, model_validator

from modules.datagen.contracts.core import Contract, Digest
from modules.datagen.contracts.episodes.persist import PlanRowRecord
from modules.datagen.runtime.episode.adapter import HarnessAgent, tool_map_from_catalog
from modules.datagen.pipelines.native.ladder import make_env, solve_ctx
from modules.datagen.sources.asr.base import HISTORY_HEAD, render_block
from modules.datagen.sources.asr.channels import CacheChannel
from modules.datagen.sources.asr.evidence import RecordedAsrEvidence
from modules.datagen.sources.base import Rejection, plan_row, put_case
from modules.datagen.sources.train import TrainDistill, train_samples


class NativeAsset(Contract):
    asset_id: str = Field(min_length=1)
    path: str = Field(min_length=1)
    sha256: Digest
    size_bytes: int = Field(ge=0, le=MAX_ASSET_BYTES)


class FrozenNativeRecord(Contract):
    source_id: str = Field(min_length=1)
    source_case_blob_sha256: Digest
    public_prompt_sha1: str = Field(pattern=r"^[0-9a-f]{40}$")
    expected_tracks: tuple[Literal["asr"], ...]
    expected_preflight_reasons: tuple[str, ...] = ()


class FrozenNativeManifest(Contract):
    schema_version: Literal[1] = 1
    record_type: Literal["frozen_native_cohort"] = "frozen_native_cohort"
    source_split: Literal["train"] = "train"
    purpose: Literal["diagnostic"] = "diagnostic"
    source_gate_hash: Digest
    cache_asset_id: str
    evidence_asset_id: str
    assets: tuple[NativeAsset, ...] = Field(min_length=1)
    records: tuple[FrozenNativeRecord, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def unique(self):
        names = [asset.asset_id for asset in self.assets]
        ids = [record.source_id for record in self.records]
        if len(names) != len(set(names)) or len(ids) != len(set(ids)):
            raise ValueError("duplicate frozen asset or source identity")
        if self.cache_asset_id == self.evidence_asset_id or not {
            self.cache_asset_id,
            self.evidence_asset_id,
        } <= set(names):
            raise ValueError(
                "native cache and evidence assets must be present and distinct"
            )
        return self


def _unique_json(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("duplicate JSON key")
        out[key] = value
    return out


def _read_asset(root: Path, asset: NativeAsset) -> bytes:
    rel = PurePosixPath(asset.path)
    if (
        rel.is_absolute()
        or ".." in rel.parts
        or "\\" in asset.path
        or any(part.endswith("_environment") for part in rel.parts)
    ):
        raise ValueError("unsafe frozen native asset path")
    path = root
    for part in rel.parts:
        path = path / part
        if path.is_symlink():
            raise ValueError("frozen native assets cannot follow symlinks")
    if not path.is_file() or path.stat().st_size != asset.size_bytes:
        raise ValueError("frozen native asset size changed")
    data = path.read_bytes()
    if (
        len(data) != asset.size_bytes
        or hashlib.sha256(data).hexdigest() != asset.sha256
    ):
        raise ValueError("frozen native asset checksum changed")
    return data


async def _native_critic(*args, **kwargs):
    from modules.datagen.agents.critic_visibility import critique_with_observations

    return await critique_with_observations(*args, **kwargs)


class FrozenNativeCohort(TrainDistill):


    kind = "c1"
    critic_for = staticmethod(_native_critic)

    def __init__(self, cfg, manifest_path: str | Path):
        super().__init__(cfg)
        path = Path(manifest_path).absolute()
        if path.is_symlink() or path.stat().st_size > MAX_ASSET_BYTES:
            raise ValueError("unsafe or oversized frozen native manifest")
        raw = path.read_bytes()
        self.manifest = FrozenNativeManifest.model_validate(
            json.loads(raw, object_pairs_hook=_unique_json)
        )
        self.manifest_sha256 = hashlib.sha256(raw).hexdigest()
        self._assets = {
            asset.asset_id: _read_asset(path.parent, asset)
            for asset in self.manifest.assets
        }
        self._records = {record.source_id: record for record in self.manifest.records}
        self._plans: dict[str, PlanRowRecord] = {}
        self._channel = self._native_channel()
        self.primary_slot_count = len(self._records)
        self.primary_keys = self.expected_keys
        self.original_prompt_sha1 = {
            (record.source_id, "asr"): record.public_prompt_sha1
            for record in self.manifest.records
        }

    @property
    def training_eligible(self):
        return False

    @property
    def release_status(self):
        return "unknown"

    @property
    def expected_keys(self):
        return frozenset(
            (record.source_id, track)
            for record in self.manifest.records
            for track in record.expected_tracks
        )

    def digest(self):
        return self.manifest_sha256

    def _native_channel(self):
        rows = [
            json.loads(line, object_pairs_hook=_unique_json)
            for line in self._assets[self.manifest.cache_asset_id]
            .decode("utf-8")
            .splitlines()
            if line.strip()
        ]
        blocks = {}
        for row in rows:
            if (
                set(row) != {"audio", "text"}
                or not isinstance(row["audio"], str)
                or not isinstance(row["text"], str)
            ):
                raise ValueError("native cache requires exact audio/text records")
            if row["audio"] in blocks:
                raise ValueError("duplicate native audio in cache")
            blocks[row["audio"]] = row["text"]
        evidence = TypeAdapter(tuple[RecordedAsrEvidence, ...]).validate_json(
            self._assets[self.manifest.evidence_asset_id]
        )
        hashes = {asset.sha256 for asset in self.manifest.assets}
        observed = {}
        for binding in evidence:
            if (
                not {
                    binding.source_artifact_sha256,
                    binding.fold_manifest_sha256,
                    binding.exclusion_receipt_sha256,
                    binding.decode_receipt_sha256,
                }
                <= hashes
            ):
                raise ValueError("native ASR binding references missing receipt bytes")
            for hypothesis in binding.hypotheses:
                sources = observed.setdefault(binding.source_audio_key, {})
                if hypothesis.source in sources:
                    raise ValueError("duplicate native hypothesis binding")
                sources[hypothesis.source] = hypothesis.text
        if set(observed) != set(blocks):
            raise ValueError("native cache and recorded evidence cover different audio")
        for audio, block in blocks.items():
            expected, _ = render_block(
                observed[audio], history=block.startswith(HISTORY_HEAD)
            )
            if block != expected:
                raise ValueError(
                    "native block differs from its recorded acoustic hypotheses"
                )
        channel = CacheChannel.__new__(CacheChannel)
        channel.blocks = MappingProxyType(blocks)
        return channel

    def configure(self, ctx):
        if not set(self._records) <= set(ctx.splits.allowed_ids):
            raise ValueError(
                "frozen native cohort includes excluded or unknown TRAIN ids"
            )
        ctx.asr = {**ctx.asr, "cache": self._channel}

    def plan(self, ctx, pilot):
        if pilot not in (None, len(self._records)):
            raise ValueError("partial pilot would change the frozen native cohort")
        self.configure(ctx)
        self._plans = {
            record.source_id: plan_row(ctx, self.kind, None, record.source_id, ("asr",))
            for record in self.manifest.records
        }
        return list(self._plans.values())


    def validate_preflight(self, slot, units):
        expected = {
            (slot.source_ref, track)
            for track in self._records[slot.source_ref].expected_tracks
        }
        got = [(unit.case.case_id, unit.track) for unit in units]
        if len(got) != len(set(got)) or set(got) != expected:
            raise ValueError("frozen native eligible-track set changed")

    def group_for(self, slot):
        return "native_session"

    def condition_for(self, slot):
        return "frozen_native"
