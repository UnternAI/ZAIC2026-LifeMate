from .base import ThinkingAgent
from ..model.verdict import ThinkingTask
from .agent_single_or_bulk import SingleOrBulkAgent
from .agent_fidelity import FidelityAgent
from .agent_temporal import TemporalAgent
from .agent_update_or_create import UpdateOrCreateAgent


def agent_for(task: ThinkingTask) -> type[ThinkingAgent]:
    return {
        ThinkingTask.UPDATE_OR_CREATE: UpdateOrCreateAgent,
        ThinkingTask.SINGLE_OR_BULK: SingleOrBulkAgent,
        ThinkingTask.TEMPORAL: TemporalAgent,
        ThinkingTask.FIDELITY: FidelityAgent,
    }[task]
