from __future__ import annotations

from typing import Literal
from typing import Annotated

from pydantic import ConfigDict
from pydantic import Field
from pydantic import JsonValue
from pydantic import SerializerFunctionWrapHandler
from pydantic import model_serializer
from pydantic.json_schema import SkipJsonSchema
from pydantic import StrictBool, StrictFloat, StrictInt, StrictStr

from modules.datagen.contracts.native import Contract
from modules.datagen.contracts.episodes.recovery import CounterRecovery

JsonType = Literal["string", "integer", "number", "boolean", "array"]


class FilterGen(Contract):


    param: str
    field: str
    op: Literal["eq", "contains", "prefix", "gte", "lte", "date_range"]


class ParamGen(Contract):
    name: str
    type: JsonType
    format: Literal["date", "date-time", "time"] | None = None
    enum: tuple[str, ...] | None = None
    minimum: float | None = None
    maximum: float | None = None
    items_type: str | None = None
    description: str
    required: bool
    x_ref_collection: str | None = None
    fuzzy: bool = False
    one_of_group: str | None = None


class BalanceGuardGen(Contract):
    collection: str
    id_param: str
    balance_field: str
    amount_param: str


class EffectGen(Contract):
    kind: Literal["list", "get", "create", "patch", "patch_all", "delete", "counter", "book"]
    collection: str
    id_param: str | None = None
    filters: tuple[FilterGen, ...] = ()
    field_map: dict[str, str] = {}
    require: dict[str, JsonValue] = {}
    counter_field: str | None = None
    delta_param: str | None = None
    bounds: tuple[float, float] | None = None
    booking_collection: str | None = None
    capacity_field: str | None = None
    payment: BalanceGuardGen | None = None

    @model_serializer(mode="wrap")
    def _omit_unset_payment(self, handler):
        out = handler(self)
        if self.payment is None:
            out.pop("payment", None)
        return out


class ToolGen(Contract):
    name: str
    kind: Literal["read", "write"]
    description: str
    params: tuple[ParamGen, ...]
    effect: EffectGen
    returns: str


class FieldGen(Contract):
    name: str
    type: JsonType
    description: str
    enum: tuple[str, ...] | None = None
    ref_collection: str | None = None


class CollectionGen(Contract):
    name: str
    id_prefix: str
    description: str
    fields: tuple[FieldGen, ...]


class AppSpecGen(Contract):
    app_id: str
    name_vi: str
    group: str
    description: str
    collections: tuple[CollectionGen, ...]
    tools: tuple[ToolGen, ...] = Field(min_length=3, max_length=9)


class ConfusableGroupGen(Contract):


    app: str
    collection: str
    ids: tuple[str, ...] = Field(min_length=2)
    distinguishing_fields: tuple[str, ...]


class WorldGen(Contract):
    current_time: str
    city: str
    user_profile: dict[str, str]
    entities: dict[str, dict[str, tuple[dict, ...]]]
    confusable_groups: tuple[
        ConfusableGroupGen, ...
    ]


class PublicTextSpanGen(Contract):


    start: Annotated[StrictInt, Field(ge=0)]
    end: Annotated[StrictInt, Field(gt=0)]


class PublicSelectorGen(Contract):
    field: str = Field(min_length=1)
    value: StrictStr | StrictInt | StrictFloat | StrictBool
    request_span: PublicTextSpanGen
    clause_span: PublicTextSpanGen


class PublicSelectionVariantGen(Contract):
    request_role: str = Field(min_length=1)
    variant_index: Annotated[StrictInt, Field(ge=0)]
    selector_conjunction: tuple[PublicSelectorGen, ...] = Field(min_length=1)
    source_relation_span: PublicTextSpanGen


class PublicRowSelectionGen(Contract):


    source_step: Annotated[StrictInt, Field(ge=0)]
    collection_path: str = Field(min_length=1)
    selected_row_path: str = Field(min_length=1)
    source_field: str = Field(min_length=1)
    variants: tuple[PublicSelectionVariantGen, ...] = Field(min_length=1)


class ValueRefGen(Contract):
    kind: Literal[
        "utterance", "result", "calc", "free_text", "enum", "history", "context"
    ]
    step: int | None = None
    path: str | None = None
    expr: str | None = None
    literal: JsonValue | None = None


    translated_from: SkipJsonSchema[str | None] = None

    public_selection: PublicRowSelectionGen | None = None

    @model_serializer(mode="wrap")
    def _dump_without_unset_translation(self, handler: SerializerFunctionWrapHandler) -> dict:
        out = handler(self)
        if out.get("translated_from") is None:
            out.pop("translated_from", None)
        if out.get("public_selection") is None:
            out.pop("public_selection", None)
        return out


class PlannedCallGen(Contract):
    tool: str
    args: dict[str, ValueRefGen]


class HistoryTurnGen(Contract):
    role: Literal["user", "assistant"]
    text_en: str
    tool_calls: tuple[PlannedCallGen, ...] = ()


class AskTargetGen(Contract):
    tool: str
    param: str
    reason: str


class EmptyReasonGen(Contract):
    kind: Literal["no_capability", "out_of_scope"]
    reason: str


class EffectClaimGen(Contract):
    app: str
    collection: str
    change: Literal["created", "patched", "deleted", "counter"]
    id_ref: str | None = None
    fields: dict[str, JsonValue] = {}


class DerivationGen(Contract):
    kind: Literal["datetime", "number"]
    expr: str
    result: str
    note: str


class BlueprintGen(Contract):
    intent_en: str
    history: tuple[HistoryTurnGen, ...]
    calls: tuple[PlannedCallGen, ...]
    ask: AskTargetGen | None
    empty: EmptyReasonGen | None
    expected_effect: tuple[EffectClaimGen, ...]
    must_say: tuple[str, ...]
    must_not_say: tuple[str, ...]
    derivations: tuple[DerivationGen, ...]
    phenomena: tuple[str, ...]
    recovery: SkipJsonSchema[CounterRecovery | None] = Field(default=None, exclude_if=lambda value: value is None)


class RecoveryBlueprintGen(BlueprintGen):


    recovery: CounterRecovery


class RequestVariantGen(Contract):
    model_config = ConfigDict(populate_by_name=True)

    audio_text: str

    speech_register: Literal["casual", "polite", "terse", "rambling"] = Field(
        alias="register"
    )
    opener: str


class RequestGen(Contract):
    variants: tuple[RequestVariantGen, ...]
    history_texts: tuple[str, ...]


class ToolDescGen(Contract):
    name: str
    description: str
    params: dict[str, str]


class RestyleGen(Contract):
    app_description: str
    tools: tuple[ToolDescGen, ...]


class ReviewVerdictGen(Contract):


    request_realistic: bool
    calls_necessary: bool
    request_fulfilled: bool
    values_grounded: bool
    single_reading: bool
    results_coherent: bool
    reasons: tuple[str, ...] = ()


class CriticVerdictGen(Contract):
    verdict: Literal["needs_ask", "out_of_scope", "actionable", "unclear"]
    missing_param: str | None = None
    tool: str | None = None
    reason: str
