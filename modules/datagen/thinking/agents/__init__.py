from ._shared.agent import ThinkingAgent
from ._shared.contracts import ThinkingTask
from .single_or_bulk.agent import SingleOrBulkAgent
from .update_or_create.agent import UpdateOrCreateAgent


def agent_for(task: ThinkingTask) -> type[ThinkingAgent]:
    return {
        ThinkingTask.UPDATE_OR_CREATE: UpdateOrCreateAgent,
        ThinkingTask.SINGLE_OR_BULK: SingleOrBulkAgent,
    }[task]
