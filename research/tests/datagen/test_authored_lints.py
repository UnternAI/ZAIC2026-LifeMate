from pathlib import Path

import pytest

from modules.datagen.agents.native.writers import DomainCard
from modules.datagen.contracts.episodes.gen import AppSpecGen
from modules.datagen.contracts.episodes.gen import BlueprintGen
from modules.datagen.contracts.episodes.gen import CollectionGen
from modules.datagen.contracts.episodes.gen import DerivationGen
from modules.datagen.contracts.episodes.gen import EffectGen
from modules.datagen.contracts.episodes.gen import FieldGen
from modules.datagen.contracts.episodes.gen import ParamGen
from modules.datagen.contracts.episodes.gen import PlannedCallGen
from modules.datagen.contracts.episodes.gen import RequestGen
from modules.datagen.contracts.episodes.gen import RequestVariantGen
from modules.datagen.contracts.episodes.gen import ToolGen
from modules.datagen.contracts.episodes.gen import ValueRefGen
from modules.datagen.sources.authored import lints
from modules.datagen.sources.authored.flows import FLOWS
from modules.datagen.sources.authored.pack import AppEntry
from modules.datagen.sources.authored.pack import AuthoredPack
from modules.datagen.sources.authored.pack import CellDoc
from modules.datagen.sources.authored.pack import FamilyDoc
from modules.datagen.sources.authored.pack import FlowDoc
from modules.datagen.sources.authored.pack import LinkDoc
from modules.datagen.sources.authored.pack import ScenarioDoc
from modules.datagen.sources.authored.tables import SLOT_TABLES
from modules.datagen.sources.authored.tables import plan_for
from modules.datagen.world.appspec import StyleKnobs


def P(name, type="string", **kw) -> ParamGen:
    kw.setdefault("description", name)
    kw.setdefault("required", True)
    return ParamGen(name=name, type=type, **kw)


def T(name, kind, effect, collection, params=(), **effect_kw) -> ToolGen:
    return ToolGen(
        name=name,
        kind=kind,
        description=name,
        params=tuple(params),
        effect=EffectGen(kind=effect, collection=collection, **effect_kw),
        returns="invented",
    )


def app(app_id, tools, collections=("items",)) -> AppSpecGen:
    cols = tuple(
        CollectionGen(name=c, id_prefix=c[:2], description=c, fields=(FieldGen(name="label", type="string", description="x"),))
        for c in collections
    )
    return AppSpecGen(app_id=app_id, name_vi=app_id, group="invented", description=app_id, collections=cols, tools=tuple(tools))


def partner1() -> AppSpecGen:
    return app(
        P1_ID,
        [
            T("list_tickets", "read", "list", "tickets"),
            T("open_ticket", "write", "create", "tickets", [P("bike_label", fuzzy=True), P("owner_phone"), P("fee", "number")]),
            T("close_ticket", "write", "patch", "tickets", [P("ticket_id", x_ref_collection="tickets")], id_param="ticket_id"),
        ],
        collections=("tickets",),
    )


def partner2() -> AppSpecGen:
    return app(
        P2_ID,
        [
            T("browse_plants", "read", "list", "plants", [P("kind_name", fuzzy=True, required=False)]),
            T("order_plant", "write", "create", "orders", [P("plant_id", x_ref_collection="plants"), P("quantity", "integer")]),
            T("pickup_slot", "write", "create", "pickups", [P("pickup_at", format="date-time")]),
        ],
        collections=("plants", "orders", "pickups"),
    )


def L(src, path, tgt, param, kind) -> LinkDoc:
    return LinkDoc(source_tool=src, source_path=path, target_tool=tgt, target_param=param, kind=kind)


_CARD = DomainCard(id="invented", domain="invented", group="invented", purpose="invented", capabilities=("read",))
_STYLE = StyleKnobs(
    desc_lang="vi", naming="snake", optional_density=0.3, enum_vs_free=0.5, id_prefix_style="short",
    use_xref=True, use_one_of=False,
)


def ref(kind, **kw) -> ValueRefGen:
    return ValueRefGen(kind=kind, **kw)


def call(tool, **args) -> PlannedCallGen:
    return PlannedCallGen(tool=tool, args=args)


def codes(issues) -> list[str]:
    return [i.code for i in issues]


def test_a_clean_family_passes_app_and_link_lints():
    p = pack()
    assert lints.app_issues(p) == []
    assert lints.link_shape_issues(p) == []


def test_link_coverage_count_kinds_and_directions():
    p = pack()
    p.links = links()[:3]
    assert codes(lints.link_shape_issues(p)) == ["links_cross_app", "links_kinds", "links_direction"]
    p.links = ()
    assert codes(lints.link_shape_issues(p)) == ["links_cross_app", "links_kinds", "links_direction", "links_direction"]


def test_slots_where_the_table_plans_more_hard_phenomena_than_the_cap():
    over = [
        (t, s.key)
        for t, slots in SLOT_TABLES.items()
        for s in slots
        if len(set(s.phenomena) & lints.HARD_PHENOMENA) > lints.MAX_HARD_PHENOMENA
    ]
    assert over == []


def scenario(*texts, style="spoken", twin_texts=None) -> ScenarioDoc:
    def req(ts):
        return RequestGen(
            variants=tuple(RequestVariantGen(audio_text=t, register="casual", opener="") for t in ts), history_texts=()
        )

    requests = {"v": req(texts)}
    if twin_texts is not None:
        requests["t"] = req(twin_texts)
    return ScenarioDoc(style=style, requests=requests)
