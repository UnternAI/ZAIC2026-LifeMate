from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic import JsonValue
from pydantic import SerializerFunctionWrapHandler
from pydantic import ValidationError
from pydantic import model_serializer
from pydantic import model_validator
from pydantic.json_schema import SkipJsonSchema

from modules.datagen.agents.native.writers import DomainCard
from modules.datagen.contracts.episodes.gen import AppSpecGen
from modules.datagen.contracts.episodes.gen import BlueprintGen
from modules.datagen.contracts.episodes.gen import RequestGen
from modules.datagen.contracts.episodes.gen import WorldGen
from modules.datagen.contracts.native import Contract
from modules.datagen.contracts.native import canonical_bytes
from modules.datagen.contracts.native import canonical_hash
from modules.datagen.runtime.paths import REPO
from modules.datagen.sources.asr.authored import AsrHypsGen
from modules.datagen.sources.authored.authorization_pair import AuthorizationPair
from modules.datagen.sources.curriculum.cells import Cell
from modules.datagen.sources.prepared_synthetic import MAX_ASSET_BYTES
from modules.datagen.sources.prepared_synthetic import PreparedAsset
from modules.datagen.sources.prepared_synthetic import _json
from modules.datagen.sources.prepared_synthetic import _safe_path
from modules.datagen.world.appspec import StyleKnobs

Role = Literal["M", "P1", "P2", "H"]
Stage = Literal["apps", "flows", "scenarios", "asr"]
TwinRole = Literal["v", "t"]

WORLDS = (0, 1)
WAVE_WORLDS = (2, 3)
MANIFEST = "manifest.json"

SLOT_INDEX = r"4[01]|3\d|[12]\d|\d"
SLOT_RE = re.compile(rf"^w([0-3])\.b({SLOT_INDEX})$")
TOPUP_FIRST_INDEX = 8
TOPUP_JOIN = "+"
_FAMILY_ID = r"^[a-z][a-z0-9_]{2,40}$"


class PackError(ValueError):
    ...


class PackIssue(Contract):


    path: str
    code: str
    message: str


class AppEntry(Contract):
    role: Role
    kind: DomainCard
    style: StyleKnobs


class FamilyDoc(Contract):
    record_type: Literal["authored_family.v1"] = "authored_family.v1"
    family_id: str = Field(pattern=_FAMILY_ID)
    cluster: str
    tier: Literal["near", "guess", "adjacent"]
    table: Literal["A", "B"]
    dev_synth: bool
    apps: tuple[AppEntry, ...]
    traps: tuple[str, ...] = ()


    wave: SkipJsonSchema[Literal["W1", "W2", "W3C"] | None] = None
    wave_skip: SkipJsonSchema[tuple[str, ...]] = ()


    topup: SkipJsonSchema[str | None] = None
    topup_skip: SkipJsonSchema[tuple[str, ...]] = ()
    authorization_pair: SkipJsonSchema[AuthorizationPair | None] = None

    @model_validator(mode="after")
    def _wave_fields(self) -> FamilyDoc:
        if self.wave_skip and self.wave is None:
            raise ValueError("wave_skip needs a wave")
        bad = [k for k in self.wave_skip if not (SLOT_RE.match(k) and int(k[1]) in WAVE_WORLDS)]
        if bad or len(set(self.wave_skip)) != len(self.wave_skip):
            raise ValueError(f"wave_skip holds distinct slot keys of the worlds {WAVE_WORLDS}: {bad or self.wave_skip}")
        return self

    @model_validator(mode="after")
    def _topup_fields(self) -> FamilyDoc:
        if self.topup is not None:
            from modules.datagen.sources.authored.tables import TOPUP_TABLES

            names = topup_names(self.topup)
            if not names or any(n not in TOPUP_TABLES for n in names) or len(set(names)) != len(names) or TOPUP_JOIN.join(names) != self.topup:
                raise ValueError(f"topup {self.topup!r} is not a top-up table; one of {sorted(TOPUP_TABLES)} (several: joined by {TOPUP_JOIN!r}, each once)")
        if self.topup_skip and self.topup is None:
            raise ValueError("topup_skip needs a topup")
        bad = [k for k in self.topup_skip if not is_topup_key(k)]
        if bad or len(set(self.topup_skip)) != len(self.topup_skip):
            raise ValueError(f"topup_skip holds distinct top-up slot keys (w0 / w1, b{TOPUP_FIRST_INDEX} and above): {bad or self.topup_skip}")
        if self.authorization_pair is not None:
            pair = self.authorization_pair
            if "B9" not in topup_names(self.topup) or pair.family != self.family_id or (pair.act_slot, pair.withdrawn_slot) != ("w1.b40", "w1.b41"):
                raise ValueError("authorization_pair must bind this family's registered B9 slots")
            if pair.act_slot in self.topup_skip or pair.withdrawn_slot in self.topup_skip:
                raise ValueError("B9 pair members cannot be individually skipped")
        return self

    @model_serializer(mode="wrap")
    def _dump_without_unset_wave(self, handler: SerializerFunctionWrapHandler) -> dict:
        out = handler(self)
        if out.get("wave") is None:
            out.pop("wave", None)
        if not out.get("wave_skip"):
            out.pop("wave_skip", None)
        if out.get("topup") is None:
            out.pop("topup", None)
        if not out.get("topup_skip"):
            out.pop("topup_skip", None)
        if out.get("authorization_pair") is None:
            out.pop("authorization_pair", None)
        return out


class LinkDoc(Contract):


    source_tool: str
    source_path: str
    target_tool: str
    target_param: str
    kind: Literal["id", "text", "number", "datetime", "phone"]


class CellDoc(Contract):


    behaviour: Literal["act", "read_only", "ask", "empty"]
    reads_before_write: int = Field(ge=0)
    writes: int = Field(ge=0)
    provenance: tuple[str, ...] = ()
    phenomena: tuple[str, ...] = ()
    history: Literal["none", "prior_task", "answer_question", "self_correction"]
    multi_app: bool
    ask_kind: Literal["missing_value", "ambiguous_ref", "not_found"] | None = None
    empty_kind: Literal["no_capability", "out_of_scope"] | None = None

    def to_cell(self) -> Cell:
        return Cell(
            behaviour=self.behaviour,
            reads_before_write=self.reads_before_write,
            writes=self.writes,
            provenance=frozenset(self.provenance),
            phenomena=frozenset(self.phenomena),
            history=self.history,
            multi_app=self.multi_app,
            ask_kind=self.ask_kind,
            empty_kind=self.empty_kind,
        )


class DecidedByDoc(Contract):


    step: int = Field(ge=0)
    path: str
    value: JsonValue
    text_en: str

    op: SkipJsonSchema[Literal["lt", "le", "gt", "ge", "eq", "ne"] | None] = None
    limit: SkipJsonSchema[JsonValue | None] = None

    @model_serializer(mode="wrap")
    def _dump_without_unset_comparison(self, handler: SerializerFunctionWrapHandler) -> dict:
        out = handler(self)
        if out.get("op") is None:
            out.pop("op", None)
            out.pop("limit", None)
        return out


class FlowDoc(Contract):


    flow: str
    main_role: Role = "M"
    cell: CellDoc
    twin: bool = False
    blueprint: BlueprintGen

    decided_by: SkipJsonSchema[DecidedByDoc | None] = None


    not_called: SkipJsonSchema[str | None] = None

    @model_serializer(mode="wrap")
    def _dump_without_unset_decided_by(self, handler: SerializerFunctionWrapHandler) -> dict:
        out = handler(self)
        if out.get("decided_by") is None:
            out.pop("decided_by", None)
        if out.get("not_called") is None:
            out.pop("not_called", None)
        return out


class ScenarioDoc(Contract):


    style: Literal["spoken", "written"]
    requests: dict[TwinRole, RequestGen]


class AsrRoleDoc(Contract):
    variants: tuple[AsrHypsGen, ...]
    history: tuple[AsrHypsGen, ...]


class AsrDoc(Contract):
    hyps: dict[TwinRole, AsrRoleDoc]


class PackManifest(Contract):
    record_type: Literal["authored_family_pack.v1"] = "authored_family_pack.v1"
    family_id: str = Field(pattern=_FAMILY_ID)
    stage: Stage
    files: tuple[PreparedAsset, ...]


def topup_names(topup: str | None) -> tuple[str, ...]:

    return tuple(n for n in (topup or "").split(TOPUP_JOIN) if n)


def is_topup_key(key: str) -> bool:

    m = SLOT_RE.match(key)
    return bool(m) and int(m.group(1)) in WORLDS and int(m.group(2)) >= TOPUP_FIRST_INDEX


def parse_slot(key: str) -> tuple[int, int]:
    m = SLOT_RE.match(key)
    if not m:
        raise PackError(f"slot {key!r} is not of the form w<0|1>.b<digit>")
    return int(m.group(1)), int(m.group(2))


def declared_worlds(root: Path) -> tuple[int, ...]:

    try:
        raw = json.loads((root / "family.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return WORLDS
    return (*WORLDS, *WAVE_WORLDS) if isinstance(raw, dict) and raw.get("wave") else WORLDS


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def one_of_alternatives(spec: AppSpecGen) -> AppSpecGen:

    tools = []
    for tool in spec.tools:
        labels = [p.one_of_group for p in tool.params if p.one_of_group]
        params = tuple(
            p.model_copy(update={"one_of_group": f"{p.one_of_group}:{p.name}"})
            if p.one_of_group and labels.count(p.one_of_group) > 1
            else p
            for p in tool.params
        )
        tools.append(tool.model_copy(update={"params": params}))
    return spec.model_copy(update={"tools": tuple(tools)})


@dataclass
class AuthoredPack:


    root: Path
    world_set: tuple[int, ...] = WORLDS
    family: FamilyDoc | None = None
    apps: dict[str, AppSpecGen] = field(default_factory=dict)
    links: tuple[LinkDoc, ...] = ()
    worlds: dict[int, WorldGen] = field(default_factory=dict)
    flows: dict[str, FlowDoc] = field(default_factory=dict)
    scenarios: dict[str, ScenarioDoc] = field(default_factory=dict)
    asr: dict[str, AsrDoc] = field(default_factory=dict)
    digests: dict[str, str] = field(default_factory=dict)
    manifest: PackManifest | None = None
    issues: list[PackIssue] = field(default_factory=list)


    @staticmethod
    def resolve_root(path: str | Path) -> Path:
        p = Path(path)
        if not p.is_absolute():
            p = REPO / p
        return p.parent if p.name == MANIFEST else p

    @classmethod
    def load(cls, path: str | Path, *, strict: bool = True) -> AuthoredPack:
        root = cls.resolve_root(path)
        if not root.is_dir():
            raise PackError(f"pack directory not found: {root}")
        pack = cls(root=root, world_set=declared_worlds(root))
        for rel in pack._listing():
            pack._read(rel)
        pack._structure()
        pack._read_manifest(strict)
        if strict and pack.issues:
            first = pack.issues[0]
            raise PackError(
                f"{len(pack.issues)} pack issue(s); first: {first.path or '<pack>'}: {first.code}: {first.message}"
            )
        return pack

    def _issue(self, path: str, code: str, message: str) -> None:
        self.issues.append(PackIssue(path=path, code=code, message=message))

    def _listing(self) -> list[str]:

        out = []
        for p in sorted(self.root.rglob("*")):
            rel = p.relative_to(self.root).as_posix()
            if p.is_dir() or rel == MANIFEST:
                continue
            out.append(rel)
        return out


    def _read_manifest(self, strict: bool) -> None:
        path = self.root / MANIFEST
        if not path.is_file():
            if strict:
                self._issue(MANIFEST, "missing", "the pack is not sealed")
            return
        try:
            self.manifest = PackManifest.model_validate(_json(path.read_bytes()))
        except (ValueError, ValidationError, TypeError) as e:
            self._issue(MANIFEST, "invalid", _short(e))
            return
        if not strict:
            return
        pinned = {a.path: a for a in self.manifest.files}
        for rel in sorted(set(pinned) | set(self.digests)):
            if rel not in self.digests:
                self._issue(rel, "pinned_file_missing", "listed in the manifest, not on disk")
            elif rel not in pinned:
                self._issue(rel, "unpinned_file", "on disk, not in the manifest")
            elif pinned[rel].sha256 != self.digests[rel]:
                self._issue(rel, "sha256_mismatch", "file changed after the pack was sealed")
        if self.family and self.manifest.family_id != self.family.family_id:
            self._issue(MANIFEST, "family_id", "manifest names another family")
        if STAGES.index(self.manifest.stage) > STAGES.index(self.stage() or "apps"):
            self._issue(MANIFEST, "stage", f"manifest says {self.manifest.stage}, pack is at {self.stage()}")


    def stage(self) -> Stage | None:

        if (
            self.family is None
            or set(self.apps) != set(ROLES)
            or set(self.worlds) != set(self.world_set)
            or "links.json" not in self.digests
        ):
            return None
        if not self.flows:
            return "apps"
        if set(self.scenarios) != set(self.flows):
            return "flows"
        if set(self.asr) != set(self.scenarios):
            return "scenarios"
        return "asr"

    def app_ids(self) -> dict[str, str]:

        return {role: spec.app_id for role, spec in self.apps.items()}

    def slot_keys(self, select: str | None = None) -> list[str]:

        keys = sorted(self.flows, key=parse_slot)
        if not select:
            return keys
        tokens = [t.strip() for t in select.split(",") if t.strip()]
        worlds = tuple(f"w{w}" for w in self.world_set)
        for t in tokens:
            if t not in worlds and parse_slot(t)[0] not in self.world_set:

                raise PackError(f"slot {t!r} is not of the form w<0|1>.b<digit>")
        out = [k for k in keys if k in tokens or k.split(".")[0] in tokens]
        if not out:
            raise PackError(f"selector {select!r} matches no slot of the pack")
        return out

    def refs(self, select: str | None = None) -> list[str]:

        if self.family is None:
            raise PackError("pack has no family.json")
        return [f"{self.family.family_id}.{k}" for k in self.slot_keys(select)]

    def identity(self, select: str | None = None) -> dict:

        return {
            "source": "authored_families",
            "family": self.family.family_id if self.family else None,
            "files": len(self.digests),
            "files_sha256": canonical_hash(sorted(self.digests.items())),
            "select": select or None,
        }


    def seal(self) -> PackManifest:

        stage = self.stage()
        if self.issues or self.family is None or stage is None:
            raise PackError("only a pack without issues, complete at some stage, can be sealed")
        manifest = PackManifest(
            family_id=self.family.family_id,
            stage=stage,
            files=tuple(
                PreparedAsset(
                    path=rel, sha256=sha, bytes=(self.root / rel).stat().st_size
                )
                for rel, sha in sorted(self.digests.items())
            ),
        )
        (self.root / MANIFEST).write_bytes(
            canonical_bytes(manifest.model_dump(mode="json")) + b"\n"
        )
        self.manifest = manifest
        return manifest


def _short(e: Exception) -> str:

    if isinstance(e, ValidationError):
        parts = [
            f"{'.'.join(str(x) for x in err['loc'])}: {err['msg']}"
            for err in e.errors()[:3]
        ]
        more = len(e.errors()) - len(parts)
        return "; ".join(parts) + (f"; +{more} more" if more > 0 else "")
    return str(e)[:300]


def dump(doc: Contract | list | tuple) -> str:

    if isinstance(doc, (list, tuple)):
        value = [d.model_dump(mode="json", by_alias=True) for d in doc]
    else:
        value = doc.model_dump(mode="json", by_alias=True)
    return json.dumps(value, ensure_ascii=False, indent=2) + "\n"
