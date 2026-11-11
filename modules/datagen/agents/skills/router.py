from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

from modules.datagen.contracts.thinking import ActionStage


class ThinkingSkill(StrEnum):
    IDENTITY = "identity"
    SCOPE = "scope"
    FIDELITY = "fidelity"
    TEMPORAL = "temporal"
    COMPLETION = "completion"


@dataclass(frozen=True)
class SkillSelection:
    skills: tuple[ThinkingSkill, ...]
    evidence: tuple[str, ...]
    status: str = "selected"


def select_skills(
    tools: Mapping[str, dict],
    proposal: Mapping | None,
    *,
    stage: ActionStage | str | None = None,
) -> SkillSelection:

    stage = ActionStage(stage) if stage is not None else None
    if stage == ActionStage.TERMINAL:
        return SkillSelection((ThinkingSkill.COMPLETION,), ("runtime:terminal",))
    if proposal is None or not isinstance(proposal, Mapping):
        return SkillSelection((), (), "unclassified")
    name = proposal.get("name")
    tool = tools.get(name) if isinstance(name, str) else None
    if not isinstance(tool, Mapping):
        return SkillSelection((), (), "unclassified")
    kind = tool.get("kind")
    if stage is None:
        stage = {"read": ActionStage.READ, "write": ActionStage.MUTATION}.get(
            kind, ActionStage.UNKNOWN
        )
    if stage == ActionStage.UNKNOWN:
        return SkillSelection((), (), "unclassified")
    if stage == ActionStage.CLARIFICATION:
        return SkillSelection(
            (ThinkingSkill.IDENTITY, ThinkingSkill.SCOPE), ("runtime:clarification",)
        )
    schema = tool.get("parameters", {})
    if not isinstance(schema, Mapping):
        return SkillSelection((), (), "unclassified")
    selected = set()
    evidence = []
    if stage == ActionStage.MUTATION:
        selected.update((ThinkingSkill.IDENTITY, ThinkingSkill.SCOPE))
        evidence.append("catalog:write")
    elif stage == ActionStage.READ:
        selected.add(ThinkingSkill.IDENTITY)
        evidence.append("catalog:read")
    required = schema.get("required", ())
    required = (
        set(required)
        if isinstance(required, (list, tuple))
        and all(isinstance(k, str) for k in required)
        else set()
    )
    props = schema.get("properties", {})
    if (
        stage == ActionStage.MUTATION
        and isinstance(props, Mapping)
        and set(props) - required
    ):
        selected.add(ThinkingSkill.FIDELITY)
        evidence.append("schema:optional_arguments")
    for path, value in _properties(schema):
        format_ = value.get("format")
        if (
            isinstance(format_, str)
            and format_ in {"date", "time", "date-time", "duration"}
        ) or value.get("x-temporal") is True:
            selected.add(ThinkingSkill.TEMPORAL)
            evidence.append(f"schema:{path}:temporal")
        if value.get("x-match") == "fuzzy" or value.get("x-content") == "free_text":
            selected.add(ThinkingSkill.FIDELITY)
            evidence.append(f"schema:{path}:free_text")
        if isinstance(value.get("x-ref"), str):
            selected.add(ThinkingSkill.IDENTITY)
            evidence.append(f"schema:{path}:reference")
    order = tuple(ThinkingSkill)
    return SkillSelection(
        tuple(skill for skill in order if skill in selected), tuple(evidence)
    )


def messages_for_selection(selection: SkillSelection):

    from modules.datagen.agents.prompts.profiles import AgentMessages, compose_profiles
    from modules.datagen.agents.skills.identity import PROMPT as identity
    from modules.datagen.agents.skills.scope import PROMPT as scope
    from modules.datagen.agents.skills.fidelity import PROMPT as fidelity
    from modules.datagen.agents.skills.temporal import PROMPT as temporal

    profiles = {
        ThinkingSkill.IDENTITY: identity,
        ThinkingSkill.SCOPE: scope,
        ThinkingSkill.FIDELITY: fidelity,
        ThinkingSkill.TEMPORAL: temporal,
    }
    selected = tuple(profiles[skill] for skill in selection.skills if skill in profiles)
    return AgentMessages(compose_profiles(selected)) if selected else None
