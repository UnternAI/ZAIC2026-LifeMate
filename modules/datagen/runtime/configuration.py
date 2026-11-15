from __future__ import annotations

import copy
import datetime
import hashlib
import math
import stat
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any
from typing import Literal

import yaml
from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import model_serializer
from pydantic import model_validator

from modules.datagen.contracts.native import Contract
from modules.datagen.contracts.native import canonical_hash
from modules.datagen.runtime.paths import CONFIGS
from modules.datagen.runtime.paths import REPO
from modules.datagen.runtime.paths import denylist_path

if TYPE_CHECKING:
    from modules.datagen.runtime.providers.probe import ProbeReport


class _Cfg(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


def _sums_to_one(name: str, d: dict[str, float]) -> None:
    if abs(sum(d.values()) - 1.0) > 1e-6:
        raise ValueError(f"{name} must sum to 1, got {sum(d.values()):.6f}")


class RunCfg(_Cfg):
    name: str
    out_root: str
    seed: int
    cache: Literal["off", "write", "replay"]
    pilot_slots: int | None = None


class PinsCfg(_Cfg):
    source_revision: str
    tokenizer_dir: str | None = None
    tokenizer_sha256: str | None = None
    parity_receipt: str | None = None
    renderer: str | None = (
        None
    )


class SplitsCfg(_Cfg):
    exclude_ids: tuple[str, ...]
    exclude_apps: tuple[str, ...]
    dev_synth_app_frac: float


class ConcurrencyCfg(_Cfg):
    start: int
    cap: int


class PricingCfg(_Cfg):
    input_miss_per_m: Decimal
    input_hit_per_m: Decimal
    output_per_m: Decimal | None = None
    peak_multiplier: Decimal = Decimal(1)
    peak_windows_utc: tuple[str, ...] = ()


class LadderRungCfg(_Cfg):
    provider: str
    effort: Literal["low", "high", "max"]
    k: int
    cells: Literal["all", "hard"] = "all"


class RoleCfg(_Cfg):
    provider: str
    effort: Literal["low", "high", "max"]
    frac: float | None = None


class PostSolveRepairCfg(_Cfg):
    rounds: int = Field(default=1, ge=1, le=2, strict=True)


class BudgetCfg(_Cfg):
    usd_cap: Decimal
    per_case_usd: dict[str, Decimal]
    kimi_modal_hours: float
    price_mode: Literal["peak_reserve"]
    offpeak_only: bool
    max_uncertain: int
    on_model_drift: Literal["halt"]


class C1Cfg(_Cfg):
    tracks: tuple[Literal["text", "asr"], ...]
    student_hardness: str | None = None
    k_fail: int
    k_pass: int
    k_default: int


class C2Cfg(_Cfg):
    apps: int
    worlds_per_app: int
    blueprints_per_world: int
    variants_per_blueprint: int
    max_kept_per_app: int
    distractor_apps: tuple[int, int]
    multi_app: float
    twins: Literal["pair_ask", "independent"]
    mix: dict[str, float]
    min_2read_frac_act: float
    provenance: dict[str, float]
    history: dict[str, float]
    phenomena: dict[str, float]
    ask_kinds: dict[str, float]
    empty_kinds: dict[str, float]
    reweight_bounds: tuple[float, float]
    cell_weights: str | None = None

    @model_validator(mode="after")
    def _sums(self) -> C2Cfg:
        for name in ("mix", "provenance", "history", "ask_kinds", "empty_kinds"):
            _sums_to_one(f"cases.c2.{name}", getattr(self, name))
        return self


class C4Cfg(_Cfg):
    enabled: bool
    packets: str | None = None
    modes: tuple[Literal["pre", "post"], ...]
    post_allowed: tuple[str, ...]
    k: int


class C5Cfg(_Cfg):
    enabled: bool
    k: int
    temperature: float
    keep_per_id: int
    only_greedy_fail: bool


class CasesCfg(_Cfg):
    c1: C1Cfg
    c2: C2Cfg
    c3: C3Cfg
    c4: C4Cfg
    c5: C5Cfg
    c6: C6Cfg


class RenderTrackCfg(_Cfg):


    rules: Literal["v2", "v2us", "v2_en2", "v2us_en2", "v2us_en2_aod2", "v2_en2_onecall_v1"]
    spoken: bool
    app_block: bool
    speech_tool: bool
    speech_mode: Literal["none"]


class RenderCfg(_Cfg):
    text: RenderTrackCfg
    asr: RenderTrackCfg
    train_keep_reasoning: bool
    infer_keep_reasoning: bool
    result_limit: int


CaseType = Literal["agree", "gip_right", "whisper_right", "neither"]


class WhisperDigitsCfg(_Cfg):


    multi: float = Field(ge=0, le=1)
    single: float = Field(ge=0, le=1)


class AsrCfg(_Cfg):
    oof_block_cache: str | None = None
    oof_main: str | None = None
    oof_alt: str | None = None
    noise_model: str | None = None
    tts: str | None = None


    speech_format: Literal["diff_v1", "agree_or_dual_v1"] | None = None


    case_mix: CaseMixCfg | None = None


    seed_offset: int | None = Field(default=None, ge=0, le=99)

    @model_validator(mode="before")
    @classmethod
    def _case_mix_file(cls, data: Any) -> Any:
        if isinstance(data, dict) and isinstance(data.get("case_mix"), str):
            path = Path(data["case_mix"])
            data = {**data, "case_mix": _read_config_layer(path if path.is_absolute() else REPO / path)}
        return data

    @model_validator(mode="after")
    def _case_mix_needs_noise(self) -> AsrCfg:
        if self.case_mix is not None and not self.noise_model:
            raise ValueError("asr.case_mix draws from the joint noise model: set asr.noise_model as well")
        return self

    @model_serializer(mode="wrap")
    def _omit_unset_speech_format(self, handler):

        out = handler(self)
        if isinstance(out, dict):
            for key in ("speech_format", "case_mix", "seed_offset"):
                if out.get(key) is None:
                    out.pop(key, None)
        return out


class ParityCfg(_Cfg):
    v6_text_rows: str | None = None
    v6_asr_rows: str | None = None
    v6_thinking_text: str | None = None
    v6_thinking_asr: str | None = None
    n_ids: int


class Config(_Cfg):
    recipe_type: Literal["episode_curriculum"] = "episode_curriculum"
    pipeline: Literal["synthesize", "diagnose"] = "synthesize"
    c2_source: Literal[
        "synthetic",
        "completion_curriculum",
        "intent_curriculum",
        "targeted_repair",
        "prepared_synthetic",
        "authored_families",
    ] = "synthetic"
    c2_prepared_manifest: str | None = None


    c2_authored_pack: str | None = None
    c2_authored_select: str | None = None


    c2_authored_distractors: str | None = None


    c2_authored_tracks: Literal["text", "asr"] | None = None
    c2_authored_noise_seed_mode: Literal["source_v1"] | None = None
    c2_authored_catalog_form: Literal["legacy", "btc_v1"] = "legacy"
    case_kinds: tuple[Literal["c1", "c2", "c3", "c4", "c5"], ...] | None = None
    run: RunCfg
    pins: PinsCfg
    splits: SplitsCfg
    providers: dict[str, ProviderCfg]
    student: StudentCfg
    roles: RolesCfg
    budget: BudgetCfg
    cases: CasesCfg
    gates: GatesCfg
    render: RenderCfg
    asr: AsrCfg
    parity: ParityCfg


    def selected_case_kinds(self) -> tuple[str, ...]:

        if self.case_kinds is not None:
            return self.case_kinds
        if self.c2_source != "synthetic":
            return ("c2",)
        return (
            "c1",
            "c2",
            "c3",
            *(kind for kind in ("c4", "c5") if getattr(self.cases, kind).enabled),
        )


    @model_validator(mode="after")
    def _providers_resolve(self) -> Config:
        used = [
            self.roles.writer.provider,
            self.roles.critic.provider,
            self.roles.audit.provider,
            *(r.provider for r in self.roles.solver_ladder),
            *([self.roles.reviewer.provider] if self.roles.reviewer else []),
        ]
        for name in dict.fromkeys([*used, *self.providers]):
            self.resolve_profile(name)
        return self

    def resolve_alias(self, name: str) -> str:

        seen: list[str] = []
        while True:
            if name not in self.providers:
                raise ValueError(f"unknown provider profile {name!r}")
            if name in seen:
                raise ValueError(f"alias cycle {' -> '.join([*seen, name])}")
            seen.append(name)
            target = self.providers[name].alias
            if target is None:
                return name
            name = target

    def resolve_profile(self, name: str) -> ProviderCfg:
        return self.providers[self.resolve_alias(name)]

    @model_serializer(mode="wrap")
    def _omit_unset_authored_pack(self, handler):

        out = handler(self)
        if isinstance(out, dict):
            if out.get("c2_authored_catalog_form") == "legacy":
                out.pop("c2_authored_catalog_form", None)
            for key in ("c2_authored_pack", "c2_authored_select", "c2_authored_distractors", "c2_authored_tracks", "c2_authored_noise_seed_mode"):
                if out.get(key) is None:
                    out.pop(key, None)
        return out

    def config_hash(self) -> str:
        value = self.model_dump(mode="json")
        if self.cases.c3.ids_file:
            from modules.datagen.sources.curriculum.splits import read_id_list

            value = {"configuration": value, "c3_ids": sorted(set(read_id_list(self.cases.c3.ids_file)))}
        if self.cases.c3.alias_table_file:
            value = {"configuration": value, "c3_alias_table_sha256": hashlib.sha256(
                Path(self.cases.c3.alias_table_file).read_bytes()).hexdigest()}
        if self.c2_source == "authored_families":
            from modules.datagen.sources.authored.pack import AuthoredPack


            pack = AuthoredPack.load(self.c2_authored_pack, strict=False)
            value = {
                "configuration": value,
                "authored_pack": pack.identity(self.c2_authored_select),
            }
            if self.c2_authored_distractors:
                from modules.datagen.sources.authored import distractors


                try:
                    slots = pack.slot_keys(self.c2_authored_select)
                except ValueError:
                    slots = None
                bound = distractors.digest(
                    distractors.load(
                        self.c2_authored_distractors,
                        pack.family.family_id if pack.family else "",
                    ),
                    slots,
                )
                if bound:
                    value["authored_distractors"] = bound
        if self.c2_source == "prepared_synthetic":
            from modules.datagen.sources.prepared_synthetic import (
                PreparedSyntheticSource,
            )


            value = {
                "configuration": value,
                "prepared_source": PreparedSyntheticSource(
                    self, self.c2_prepared_manifest
                ).identity_manifest(),
            }
        return canonical_hash(value)


def c2_families_scope(config_hash: str, domains_path: Path | None = None) -> str:

    return canonical_hash((config_hash, domains_yaml_hash(domains_path)))[:16]


def _merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = (
            _merge(out[k], v)
            if isinstance(v, dict) and isinstance(out.get(k), dict)
            else copy.deepcopy(v)
        )
    return out


def load_config(*paths: Path, overrides: dict | None = None) -> Config:

    layers = [Path(p).expanduser() for p in paths]
    if not layers:
        layers = [(CONFIGS / "recipes" / "episode_curriculum.yaml").resolve()]
    merged: dict[str, Any] = {}
    for p in layers:
        merged = _merge(merged, _read_config_layer(p))
    if overrides:
        merged = _merge(merged, overrides)
    return Config.model_validate(merged)


def _tree_hash(root: Path, *patterns: str) -> str:
    files = sorted(
        f
        for pat in patterns
        for f in root.glob(pat)
        if f.is_file() and "__pycache__" not in f.parts
    )
    h = hashlib.sha256()
    for f in files:
        h.update(
            f.relative_to(root).as_posix().encode() + b"\0" + f.read_bytes() + b"\0"
        )
    return h.hexdigest()


def _file_sha(path: Path) -> str:
    return (
        hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "missing"
    )


class RecipeIdentity(Contract):


    config_hash: str
    code_hash: str
    vendor_pins_hash: str
    tokenizer_hash: str
    zaic_tools_hash: str
    renderer_hash: str
    gate_hash: str
    exclusions_hash: str
    denylist_hash: str
    seed: int
    served_models: dict[str, str]

    def digest(self) -> str:
        return canonical_hash(self.model_dump(mode="json"))


def recipe_identity(
    cfg: Config, probe: dict[str, ProbeReport] | None = None
) -> RecipeIdentity:

    from common.env import data_root

    from modules.datagen.runtime.dependencies import pins_hash

    pkg = REPO / "modules" / "datagen"
    tok = cfg.pins.tokenizer_dir
    return RecipeIdentity(
        config_hash=cfg.config_hash(),


        code_hash=_tree_hash(
            pkg,
            "**/*.py",
            "agents/**/*.md",
            "agents/**/*.yaml",
            "agents/**/*.yml",
            "agents/**/*.json",
        ),
        vendor_pins_hash=pins_hash(),
        tokenizer_hash=_file_sha(Path(tok) / "tokenizer.json") if tok else "unset",
        zaic_tools_hash=_tree_hash(data_root() / "train" / "zaic_tools", "**/*.py"),
        renderer_hash=cfg.pins.parity_receipt or "unset",
        gate_hash=canonical_hash(
            {
                "cfg": cfg.gates.model_dump(mode="json"),
                "code": _tree_hash(pkg, "checks/**/*.py"),
            }
        ),
        exclusions_hash=canonical_hash(
            {
                "files": {
                    rel: _file_sha(REPO / rel)
                    for rel in (*cfg.splits.exclude_ids, *cfg.splits.exclude_apps)
                },
                "dev_synth_app_frac": cfg.splits.dev_synth_app_frac,
            }
        ),
        denylist_hash=_file_sha(denylist_path(cfg)),
        seed=cfg.run.seed,
        served_models={name: r.served_model for name, r in (probe or {}).items()},
    )
