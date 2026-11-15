from __future__ import annotations

import hashlib
import json
import os
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Any
from typing import Literal

import yaml
from pydantic import Field
from pydantic import TypeAdapter
from pydantic import model_validator

from modules.datagen.agents.native.writers import DomainCard
from modules.datagen.contracts.episodes.gen import AppSpecGen
from modules.datagen.contracts.episodes.gen import BlueprintGen
from modules.datagen.contracts.episodes.gen import CollectionGen
from modules.datagen.contracts.episodes.gen import ConfusableGroupGen
from modules.datagen.contracts.episodes.gen import DerivationGen
from modules.datagen.contracts.episodes.gen import EffectClaimGen
from modules.datagen.contracts.episodes.gen import EffectGen
from modules.datagen.contracts.episodes.gen import FieldGen
from modules.datagen.contracts.episodes.gen import FilterGen
from modules.datagen.contracts.episodes.gen import HistoryTurnGen
from modules.datagen.contracts.episodes.gen import ParamGen
from modules.datagen.contracts.episodes.gen import PlannedCallGen
from modules.datagen.contracts.episodes.gen import RequestGen
from modules.datagen.contracts.episodes.gen import RequestVariantGen
from modules.datagen.contracts.episodes.gen import ToolGen
from modules.datagen.contracts.episodes.gen import ValueRefGen
from modules.datagen.contracts.episodes.gen import WorldGen
from modules.datagen.contracts.native import Contract
from modules.datagen.runtime.paths import REPO
from modules.datagen.sources.asr.authored import AsrErrorGen
from modules.datagen.sources.asr.authored import AsrHypsGen
from modules.datagen.sources.authored.pack import ROLES
from modules.datagen.sources.authored.pack import AppEntry
from modules.datagen.sources.authored.pack import AsrDoc
from modules.datagen.sources.authored.pack import AsrRoleDoc
from modules.datagen.sources.authored.pack import CellDoc
from modules.datagen.sources.authored.pack import FamilyDoc
from modules.datagen.sources.authored.pack import FlowDoc
from modules.datagen.sources.authored.pack import LinkDoc
from modules.datagen.sources.authored.pack import Role
from modules.datagen.sources.authored.pack import ScenarioDoc
from modules.datagen.sources.authored.pack import dump
from modules.datagen.world.appspec import StyleKnobs

CLUSTERS = REPO / "configs" / "datagen" / "authored" / "clusters_v1.yaml"
PROMPTS = Path(__file__).resolve().parent / "prompts"


Trap = Literal["one_of", "near_duplicate_tools", "overlapping_apps", "enum_mapping", "amount_from_result", "relative_time"]
HubKind = Literal["people", "calendar", "wallet", "reminders"]
LinkKind = Literal["id", "text", "number", "datetime", "phone"]
NameLang = Literal["en", "vi_ascii"]
_APP_ID = re.compile(r"^[a-z][a-z0-9]*(?:_[a-z0-9]+){1,5}$")
_FAMILY_ID = r"^[a-z][a-z0-9_]{2,40}$"


class AppBrief(Contract):


    name_lang: NameLang
    kind: DomainCard
    style: StyleKnobs

    @model_validator(mode="after")
    def _check(self) -> AppBrief:
        k, problems = self.kind, []
        if not (_APP_ID.match(k.id) and 12 <= len(k.id) <= 30):
            problems.append(f"kind id {k.id!r}: 2-6 lowercase words joined by '_', 12-30 characters")
        if k.group not in GROUPS:
            problems.append(f"kind {k.id}: group {k.group!r} is not a train catalog group")
        if not 3 <= len(k.capabilities) <= 5:
            problems.append(f"kind {k.id}: 3 to 5 capabilities")
        heads = [c.split(":", 1)[0] for c in k.capabilities]
        if any(h not in ("read", "write") for h in heads) or not {"read", "write"} <= set(heads):
            problems.append(f"kind {k.id}: capabilities start with 'read:' or 'write:', at least one of each")
        if self.style.naming == "camel":
            problems.append(f"kind {k.id}: names are lowercase, so naming cannot be camel")
        if self.style.desc_lang == "en":
            problems.append(f"kind {k.id}: catalog descriptions are Vietnamese (desc_lang vi or mixed)")
        if not (0 <= self.style.optional_density <= 1 and 0 <= self.style.enum_vs_free <= 1):
            problems.append(f"kind {k.id}: optional_density and enum_vs_free are shares in [0, 1]")
        if problems:
            raise ValueError("; ".join(problems))
        return self


class LinkBrief(Contract):


    from_role: Role
    to_role: Role
    kind: LinkKind
    text: str = Field(min_length=10)

    @model_validator(mode="after")
    def _cross_app(self) -> LinkBrief:
        if self.from_role == self.to_role:
            raise ValueError(f"link {self.text!r} stays inside one app; links are cross-app")
        return self


class FamilyBrief(Contract):


    family_id: str = Field(pattern=_FAMILY_ID)
    cluster: str
    tier: Literal["near", "guess", "adjacent"]
    table: Literal["A", "B"]
    dev_synth: bool
    hub: HubKind
    traps: tuple[Trap, ...] = Field(min_length=2, max_length=3)
    apps: dict[Role, AppBrief]
    links: tuple[LinkBrief, ...] = Field(min_length=6, max_length=8)

    @model_validator(mode="after")
    def _check(self) -> FamilyBrief:
        problems = []
        if set(self.apps) != set(ROLES):
            problems.append(f"apps must be exactly the roles {ROLES}")
        if len(set(self.traps)) != len(self.traps):
            problems.append("traps repeat")
        hub = self.apps.get("H")
        if hub is not None and hub.kind.group != HUB_GROUPS[self.hub]:
            problems.append(f"hub {self.hub} app must have group {HUB_GROUPS[self.hub]}")
        if not any(link.from_role == "H" for link in self.links) or not any(link.to_role == "H" for link in self.links):
            problems.append("links need both directions: hub -> app and app -> hub")
        if len({link.kind for link in self.links}) < 3:
            problems.append("links need at least three value kinds")
        if problems:
            raise ValueError(f"{self.family_id}: " + "; ".join(problems))
        return self


class ClusterBrief(Contract):
    id: str = Field(pattern=r"^C[1-9]$")
    name: str
    theme: str
    dev_synth: bool


class HubBrief(Contract):
    group: str
    gist: str


class ClusterFile(Contract):


    version: str
    hub_kinds: dict[HubKind, HubBrief]
    clusters: tuple[ClusterBrief, ...]
    families: tuple[FamilyBrief, ...]

    @model_validator(mode="after")
    def _check(self) -> ClusterFile:
        problems = []
        clusters = {c.id: c for c in self.clusters}
        if len(clusters) != len(self.clusters):
            problems.append("cluster ids repeat")
        fids = [f.family_id for f in self.families]
        problems += [f"family id {i!r} repeats" for i in sorted({i for i in fids if fids.count(i) > 1})]
        app_ids = [a.kind.id for f in self.families for a in f.apps.values()]
        problems += [f"app id {i!r} repeats" for i in sorted({i for i in app_ids if app_ids.count(i) > 1})]
        problems += [f"app id {i!r} equals a family id" for i in sorted(set(app_ids) & set(fids))]
        for f in self.families:
            c = clusters.get(f.cluster)
            if c is None:
                problems.append(f"{f.family_id}: unknown cluster {f.cluster!r}")
            elif f.dev_synth != c.dev_synth:
                problems.append(f"{f.family_id}: dev_synth differs from its cluster")
        for kind, hub in self.hub_kinds.items():
            if hub.group != HUB_GROUPS[kind]:
                problems.append(f"hub kind {kind}: group {hub.group!r}")
        if problems:
            raise ValueError("; ".join(problems))
        return self

    def family(self, family_id: str) -> FamilyBrief:
        for f in self.families:
            if f.family_id == family_id:
                return f
        raise KeyError(f"no family {family_id!r} in the cluster briefs")

    def cluster(self, cluster_id: str) -> ClusterBrief:
        return next(c for c in self.clusters if c.id == cluster_id)


def load_clusters(path: str | Path | None = None) -> ClusterFile:

    return _load_clusters(str(Path(path) if path else CLUSTERS))


@lru_cache(maxsize=4)
def _load_clusters(path: str) -> ClusterFile:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return ClusterFile.model_validate(data)


def family_doc(family_id: str, path: str | Path | None = None) -> FamilyDoc:

    f = load_clusters(path).family(family_id)
    return FamilyDoc(
        family_id=f.family_id,
        cluster=f.cluster,
        tier=f.tier,
        table=f.table,
        dev_synth=f.dev_synth,
        apps=tuple(AppEntry(role=r, kind=f.apps[r].kind, style=f.apps[r].style) for r in ROLES),
        traps=f.traps,
    )


def family_brief(family_id: str, path: str | Path | None = None) -> dict:

    clusters = load_clusters(path)
    f = clusters.family(family_id)
    c = clusters.cluster(f.cluster)
    return {
        "family_id": f.family_id,
        "cluster": {"id": c.id, "name": c.name, "theme": c.theme},
        "tier": f.tier,
        "table": f.table,
        "dev_synth": f.dev_synth,
        "hub": {"kind": f.hub, "gist": clusters.hub_kinds[f.hub].gist},
        "traps": list(f.traps),
        "apps": {
            r: {
                "app_id": f.apps[r].kind.id,
                "name_lang": f.apps[r].name_lang,
                "kind": f.apps[r].kind.model_dump(mode="json"),
                "style": f.apps[r].style.model_dump(mode="json"),
            }
            for r in ROLES
        },
        "links": [link.model_dump(mode="json") for link in f.links],
        "family_json": dump(family_doc(family_id, path)),
    }


_PLACEHOLDER = re.compile(r"\{([a-z][a-z_]*)\}")


def placeholders(text: str) -> set[str]:

    return set(_PLACEHOLDER.findall(text))


def _text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, Path):
        return str(value)
    return json.dumps(value, ensure_ascii=False, indent=2)


def render(station: str, **values: Any) -> str:

    text = load_station(station)
    if station == "wave":
        plan = values.get("wave_plan")
        if isinstance(plan, str):
            try:
                plan = json.loads(plan)
            except json.JSONDecodeError:
                plan = None
        if isinstance(plan, dict) and plan.get("wave") == "W2":
            text = (PROMPTS / "wave_w2.md").read_text(encoding="utf-8")
        elif isinstance(plan, dict) and plan.get("wave") == "W3C":
            text = (PROMPTS / "wave_w3c.md").read_text(encoding="utf-8")
    if station == "topup":
        plan = values.get("topup_plan")
        if isinstance(plan, dict) and plan.get("topup") == "B3":
            text = (PROMPTS / "topup_b3.md").read_text(encoding="utf-8")
        if isinstance(plan, dict) and plan.get("topup") == "B5":
            text = (PROMPTS / "topup_b5.md").read_text(encoding="utf-8")

            values["topup_plan"] = json.dumps(plan, ensure_ascii=False, indent=1)
        if isinstance(plan, dict) and plan.get("topup") == "B6":
            text = (PROMPTS / "topup_b6.md").read_text(encoding="utf-8")
            values["topup_plan"] = json.dumps(plan, ensure_ascii=False, indent=1)
        if isinstance(plan, dict) and plan.get("topup") == "B7":
            text = (PROMPTS / "topup_b7.md").read_text(encoding="utf-8")
            values["topup_plan"] = json.dumps(plan, ensure_ascii=False, indent=1)
    need = placeholders(text)
    if "field_guide" in need and "field_guide" not in values:
        values["field_guide"] = field_guide(STATIONS[station])
    unknown = sorted(set(values) - need)
    if unknown:
        raise TypeError(f"station {station!r} has no placeholder {unknown}")
    missing = sorted(need - set(values))
    if missing:
        raise KeyError(f"station {station!r} needs values for {missing}")
    filled = {k: _text(v) for k, v in values.items()}
    return _PLACEHOLDER.sub(lambda m: filled[m.group(1)], text)


def clean_sha(text: str) -> str:

    return hashlib.sha256(unicodedata.normalize("NFC", text).encode("utf-8")).hexdigest()


def _p(name: str, type: str, description: str, required: bool = True, **kw: Any) -> ParamGen:
    return ParamGen(name=name, type=type, description=description, required=required, **kw)


def _f(name: str, type: str, description: str, **kw: Any) -> FieldGen:
    return FieldGen(name=name, type=type, description=description, **kw)


def _u(literal: Any) -> ValueRefGen:
    return ValueRefGen(kind="utterance", literal=literal)


DEMO_M = "demo_rowboat_dock_desk"
DEMO_H = "demo_rowing_club_roster"


def demo_style() -> StyleKnobs:
    return StyleKnobs(
        desc_lang="vi",
        naming="verb_noun",
        optional_density=0.25,
        enum_vs_free=0.3,
        id_prefix_style="short",
        use_xref=True,
        use_one_of=False,
    )


def examples() -> dict[str, list[tuple[str, str, Any, Any]]]:

    apps = demo_apps()
    links = TypeAdapter(list[LinkDoc])
    return {
        "apps": [
            ("family.json", "FamilyDoc", FamilyDoc, demo_family()),
            ("apps/<role>.json  (here apps/M.json of the demo family)", "AppSpecGen", AppSpecGen, apps["M"]),
            ("apps/<role>.json  (here apps/H.json of the demo family)", "AppSpecGen", AppSpecGen, apps["H"]),
            ("links.json", "list[LinkDoc]", links, demo_links()),
            ("worlds/w<W>.json  (here worlds/w0.json)", "WorldGen", WorldGen, demo_world()),
        ],
        "flows": [("flows/w<W>.b<B>.json", "FlowDoc", FlowDoc, demo_flow())],
        "scenarios": [("scenarios/w<W>.b<B>.json", "ScenarioDoc", ScenarioDoc, demo_scenario())],
        "asr": [("asr/w<W>.b<B>.json", "AsrDoc", AsrDoc, demo_asr())],
    }


def _schema(model: Any) -> dict:
    if isinstance(model, TypeAdapter):
        return model.json_schema()
    return model.model_json_schema()


def _example_json(value: Any) -> str:

    return dump(value).rstrip("\n")
