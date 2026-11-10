from __future__ import annotations

import copy
import datetime
import hashlib
import math
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, model_validator

from lmgen.contracts import Contract, canonical_hash
from lmgen.paths import CONFIGS, EXP, REPO, denylist_path

if TYPE_CHECKING:
    from lmgen.providers.probe import ProbeReport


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
    tri_commit: str
    hau_commit: str | None = None
    tokenizer_dir: str | None = None
    tokenizer_sha256: str | None = None
    parity_receipt: str | None = None
    renderer: str | None = None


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


class WriterCfg(_Cfg):
    provider: str
    thinking: Literal["enabled", "disabled"]
    max_tokens: int
    repair_max: int


class LadderRungCfg(_Cfg):
    provider: str
    effort: Literal["low", "high", "max"]
    k: int
    cells: Literal["all", "hard"] = "all"


class RoleCfg(_Cfg):
    provider: str
    effort: Literal["low", "high", "max"]
    frac: float | None = None


class RolesCfg(_Cfg):
    writer: WriterCfg
    solver_ladder: tuple[LadderRungCfg, ...]
    solver_max_tokens: int
    rationale_mode: Literal["inline", "plan_then_call"]
    critic: RoleCfg
    audit: RoleCfg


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


class C3Cfg(_Cfg):
    p_mask: float
    styles: dict[str, float]
    variants: int
    restyle_desc: bool
    shuffle_catalog: bool

    @model_validator(mode="after")
    def _sums(self) -> C3Cfg:
        _sums_to_one("cases.c3.styles", self.styles)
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


class C6Cfg(_Cfg):
    asr_share: float
    channel: Literal["noise", "cache", "tts"]
    resolve: Literal["all", "utterance_values"]


class CasesCfg(_Cfg):
    c1: C1Cfg
    c2: C2Cfg
    c3: C3Cfg
    c4: C4Cfg
    c5: C5Cfg
    c6: C6Cfg


class GatesCfg(_Cfg):
    extra_reads_allowed: int
    reject_extra_write_args: bool
    note_max_words: int
    think_max_tokens: int
    vi_share_max: float
    closing_top_max: float
    closing_min_n: int
    opening_top_max: float
    neardup_train: float
    neardup_accepted: float
    neardup_rate_max: float
    tvd_max: float
    row_max_tokens: int
    min_2read_frac_act_released: float
    fuzzy_f1_min: float


class RenderTrackCfg(_Cfg):
    rules: Literal["v2", "v2us"]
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


class AsrCfg(_Cfg):
    oof_block_cache: str | None = None
    oof_main: str | None = None
    oof_alt: str | None = None
    noise_model: str | None = None
    tts: str | None = None


class ParityCfg(_Cfg):
    v6_text_rows: str | None = None
    v6_asr_rows: str | None = None
    v6_thinking_text: str | None = None
    v6_thinking_asr: str | None = None
    n_ids: int


class Config(_Cfg):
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

    @model_validator(mode="after")
    def _providers_resolve(self) -> Config:
        used = [self.roles.writer.provider, self.roles.critic.provider, self.roles.audit.provider,
                *(r.provider for r in self.roles.solver_ladder)]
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

    def config_hash(self) -> str:
        return canonical_hash({"cfg": self.model_dump(mode="json")})


def _domains_value_for_hash(value: object, key_path: str) -> object:
    if isinstance(value, dict):
        return {k: _domains_value_for_hash(v, f"{key_path}.{k}" if key_path else str(k)) for k, v in value.items()}
    if isinstance(value, list):
        return [_domains_value_for_hash(v, f"{key_path}[{i}]") for i, v in enumerate(value)]
    if isinstance(value, (datetime.datetime, datetime.date)):
        return value.isoformat()
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            raise ValueError(f"configs/domains.yaml: non-finite float at {key_path or 'root'}")
    return value


def domains_yaml_hash(path: Path | None = None) -> str:

    p = CONFIGS / "domains.yaml" if path is None else Path(path)
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
    except (TypeError, ValueError) as e:
        raise ValueError(f"configs/domains.yaml: cannot hash: {e}") from e
    return canonical_hash(_domains_value_for_hash(data, ""))


def c2_families_scope(config_hash: str, domains_path: Path | None = None) -> str:

    return canonical_hash((config_hash, domains_yaml_hash(domains_path)))[:16]


def _merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def load_config(*paths: Path, overrides: dict | None = None) -> Config:

    layers = [Path(p).expanduser().resolve() for p in paths]
    base = (CONFIGS / "base.yaml").resolve()
    if not layers or layers[0] != base:
        layers.insert(0, base)
    merged: dict[str, Any] = {}
    for p in layers:
        merged = _merge(merged, yaml.safe_load(p.read_text(encoding="utf-8")) or {})
    if overrides:
        merged = _merge(merged, overrides)
    return Config.model_validate(merged)


def _tree_hash(root: Path, *patterns: str) -> str:
    files = sorted(f for pat in patterns for f in root.glob(pat) if f.is_file() and "__pycache__" not in f.parts)
    h = hashlib.sha256()
    for f in files:
        h.update(f.relative_to(root).as_posix().encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()


def _file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "missing"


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
