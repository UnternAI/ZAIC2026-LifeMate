from ..model.rules import FIDELITY_CURRENT_RULE, FIDELITY_TUNED_RULE
from ..model.verdict import ThinkingCriterion, ThinkingTask
from .base import ThinkingAgent
from .shared import AgentMessages, PromptProfile


PROMPT = PromptProfile(
    task=ThinkingTask.FIDELITY,
    criterion=ThinkingCriterion.ARGUMENT_FIDELITY,
    current_rule=FIDELITY_CURRENT_RULE,
    tuned_rule=FIDELITY_TUNED_RULE,
)


MESSAGES = AgentMessages(PROMPT)


class FidelityAgent(ThinkingAgent):
    messages = MESSAGES
