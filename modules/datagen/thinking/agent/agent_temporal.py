from ..model.rules import TEMPORAL_CURRENT_RULE, TEMPORAL_TUNED_RULE
from ..model.verdict import ThinkingCriterion, ThinkingTask
from .base import ThinkingAgent
from .shared import AgentMessages, PromptProfile


PROMPT = PromptProfile(
    task=ThinkingTask.TEMPORAL,
    criterion=ThinkingCriterion.TEMPORAL_DERIVATION,
    current_rule=TEMPORAL_CURRENT_RULE,
    tuned_rule=TEMPORAL_TUNED_RULE,
)


MESSAGES = AgentMessages(PROMPT)


class TemporalAgent(ThinkingAgent):
    messages = MESSAGES
