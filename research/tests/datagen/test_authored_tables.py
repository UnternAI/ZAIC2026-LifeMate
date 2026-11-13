from pathlib import Path

from modules.datagen.agents.native.writers import DomainCard
from modules.datagen.contracts.episodes.gen import BlueprintGen
from modules.datagen.contracts.episodes.gen import RequestGen
from modules.datagen.contracts.episodes.gen import RequestVariantGen
from modules.datagen.sources.authored.flows import FLOWS
from modules.datagen.sources.authored.flows import session_shapes
from modules.datagen.sources.authored.pack import AppEntry
from modules.datagen.sources.authored.pack import AuthoredPack
from modules.datagen.sources.authored.pack import CellDoc
from modules.datagen.sources.authored.pack import FamilyDoc
from modules.datagen.sources.authored.pack import FlowDoc
from modules.datagen.sources.authored.pack import ScenarioDoc
from modules.datagen.sources.authored.tables import SLOT_TABLES
from modules.datagen.sources.authored.tables import plan_for
from modules.datagen.sources.authored.tables import sessions
from modules.datagen.sources.authored.tables import summarize
from modules.datagen.sources.authored.tables import table_issues
from modules.datagen.sources.authored.tables import target_gaps
from modules.datagen.world.appspec import StyleKnobs


def test_every_row_is_a_shape_its_flow_can_take():
    for table, slots in SLOT_TABLES.items():
        for s in slots:
            assert (s.reads, s.writes) in session_shapes(FLOWS[s.flow]), (table, s.key, s.flow)


_CARD = DomainCard(id="invented", domain="invented", group="invented", purpose="invented", capabilities=("read",))
_STYLE = StyleKnobs(
    desc_lang="vi", naming="snake", optional_density=0.3, enum_vs_free=0.5, id_prefix_style="short",
    use_xref=True, use_one_of=False,
)
_BP = BlueprintGen(
    intent_en="invented", history=(), calls=(), ask=None, empty=None, expected_effect=(), must_say=(),
    must_not_say=(), derivations=(), phenomena=(),
)


def _planned_doc(s) -> FlowDoc:
    f = FLOWS[s.flow]
    cell = CellDoc(
        behaviour=f.behaviour,
        reads_before_write=s.reads,
        writes=s.writes,
        phenomena=s.phenomena,
        history=s.history,
        multi_app=f.multi_app,
        ask_kind=f.ask_kind,
        empty_kind=f.empty_kind,
    )
    return FlowDoc(flow=s.flow, cell=cell, twin=f.twin, blueprint=_BP)


def _codes(issues) -> list[tuple[str, str]]:
    return sorted((i.path, i.code) for i in issues)
