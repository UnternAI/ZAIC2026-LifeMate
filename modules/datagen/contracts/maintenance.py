from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import Field, JsonValue, field_validator, model_validator

from .core import Contract


class NativeOperation(StrEnum):
    READINESS = "readiness"
    STATUS = "status"
    REPORT = "report"
    PARITY = "renderer_parity"
    FIT_NOISE = "fit_asr_noise"
    STUDENT_ROLLOUT = "student_rollout"
    RESCUE = "rescue"
    PROBE = "provider_probe"
    EXPORT = "native_export"
    RELEASE = "native_release"
    PACK = "evidence_pack"
    CANDIDATE_EXPORT = "candidate_export"


class ReadinessOptions(Contract):
    build_denylist: bool = False


class ReportOptions(Contract):
    html: bool = False


    admit: Literal["ledger", "candidate"] = "ledger"


class CandidateExportOptions(Contract):


    runs: tuple[Path, ...] = Field(min_length=1)
    set_name: str = Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")


    strict: bool = False


    exclude_cases_file: Path | None = None


    row_group: str | None = Field(default=None, pattern=r"^[a-z][a-z0-9_]{0,63}$")


    row_source: str | None = Field(default=None, pattern=r"^[a-z][a-z0-9_]{0,63}$")


class ParityOptions(Contract):
    ids: int | None = Field(default=None, gt=0, strict=True)
    text_rows: Path | None = None
    asr_rows: Path | None = None
    asr_cache: Path | None = None


class NoiseOptions(Contract):
    max_ngram: int = Field(default=3, ge=1, le=8, strict=True)
    min_occ: int = Field(default=2, gt=0, strict=True)

    joint: bool = False

    raw_detail: Path | None = None

    @model_validator(mode="after")
    def raw_requires_joint(self):
        if self.raw_detail is not None and not self.joint:
            raise ValueError("raw_detail requires joint: true")
        return self


class StudentRolloutOptions(Contract):
    mode: Literal["greedy"] = "greedy"
    ids: Path | None = None
    accepted: bool = False
    track: Literal["text", "asr"] = "text"
    k: Literal[1] = 1


class ProbeOptions(Contract):
    profile: str = Field(min_length=1)
    n: int = Field(default=5, gt=0, le=100, strict=True)


OPTION_TYPES = {
    NativeOperation.READINESS: ReadinessOptions,
    NativeOperation.STATUS: Contract,
    NativeOperation.REPORT: ReportOptions,
    NativeOperation.PARITY: ParityOptions,
    NativeOperation.FIT_NOISE: NoiseOptions,
    NativeOperation.STUDENT_ROLLOUT: StudentRolloutOptions,
    NativeOperation.RESCUE: Contract,
    NativeOperation.PROBE: ProbeOptions,
    NativeOperation.EXPORT: Contract,
    NativeOperation.RELEASE: Contract,
    NativeOperation.PACK: Contract,
    NativeOperation.CANDIDATE_EXPORT: CandidateExportOptions,
}

RELEASE_OPERATIONS = frozenset(
    {
        NativeOperation.EXPORT,
        NativeOperation.RELEASE,
        NativeOperation.PACK,
        NativeOperation.CANDIDATE_EXPORT,
    }
)


class NativeMaintenanceRecipe(Contract):
    version: Literal["4"] = "4"
    recipe_type: Literal["native_operation"] = "native_operation"
    pipeline: Literal["synthesize", "diagnose", "release"]
    name: str = Field(min_length=1)
    operation: NativeOperation
    config_files: tuple[Path, ...] = Field(min_length=1)
    options: dict[str, JsonValue] = {}


    config_overrides: dict[str, JsonValue] = {}


    def typed_options(self):
        return OPTION_TYPES[self.operation].model_validate(self.options)

    @property
    def command(self):
        if self.operation == NativeOperation.FIT_NOISE or (
            self.operation == NativeOperation.READINESS
            and self.typed_options().build_denylist
        ):
            return "prepare"
        if self.operation in {
            NativeOperation.STUDENT_ROLLOUT,
            NativeOperation.RESCUE,
            NativeOperation.PROBE,
        }:
            return "run"
        if self.operation in RELEASE_OPERATIONS:
            return "export"
        return "audit"

    def resolved(self, recipe_path):
        base = Path(recipe_path).resolve().parent


        def resolve(value):
            if isinstance(value, Path):
                return absolute(value)
            if isinstance(value, (tuple, list)) and value and all(
                isinstance(item, Path) for item in value
            ):
                return tuple(absolute(item) for item in value)
            return value

        options = self.typed_options().model_dump(mode="python")
        options = {key: resolve(value) for key, value in options.items()}
        return self.model_copy(
            update={
                "config_files": tuple(absolute(path) for path in self.config_files),
                "options": self.typed_options()
                .__class__(**options)
                .model_dump(mode="json"),
            }
        )
