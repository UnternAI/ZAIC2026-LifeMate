from __future__ import annotations

ASK_ALL_REQUIRED = False


_SLOT = "@@RULE4@@"


def rule4_clause(ask_all_required: bool = False) -> str:
    if ask_all_required:
        return ALL_REQUIRED_CLAUSE
    return ONE_PARAM_CLAUSE


def apply_rule4(text: str, ask_all_required: bool = False) -> str:
    if not ask_all_required:
        return text
    return text.replace(ONE_PARAM_CLAUSE, ALL_REQUIRED_CLAUSE, 1)


def _fill(template: str, ask_all_required: bool = False) -> str:
    if template.count(_SLOT) != 1:
        raise RuntimeError("rule 4 template needs one slot")
    return template.replace(_SLOT, rule4_clause(ask_all_required), 1)


def rules_v1(ask_all_required: bool = False) -> str:
    return _RULES_V1


def rules_v2(ask_all_required: bool = False) -> str:
    return _fill(_V2_TEMPLATE, ask_all_required)


def rules_v3(ask_all_required: bool = False) -> str:
    return _fill(_V3_TEMPLATE, ask_all_required)


def rules_v2us(ask_all_required: bool = False) -> str:
    text = rules_v2(ask_all_required)
    if text.count(_V2_HEAD) != 1:
        raise RuntimeError("rules v2 head drifted")
    return text.replace(_V2_HEAD, USER_SPEECH_NOTE, 1)


def rules_by_name(ask_all_required: bool = False) -> dict[str, str]:
    return {
        "v1": rules_v1(ask_all_required),
        "v2": rules_v2(ask_all_required),
        "v3": rules_v3(ask_all_required),
        "v2us": rules_v2us(ask_all_required),
    }


RULES = rules_v1()
RULES_V2 = rules_v2(ASK_ALL_REQUIRED)
RULES_V3 = rules_v3(ASK_ALL_REQUIRED)
RULES_V2US = rules_v2us(ASK_ALL_REQUIRED)
RULES_BY_NAME = rules_by_name(ASK_ALL_REQUIRED)
