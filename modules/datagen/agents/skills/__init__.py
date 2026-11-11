from modules.datagen.agents.repair_base import ThinkingAgent
from modules.datagen.contracts.thinking import ThinkingTask
from modules.datagen.agents.skills.scope import SingleOrBulkAgent
from modules.datagen.agents.skills.fidelity import FidelityAgent
from modules.datagen.agents.skills.temporal import TemporalAgent
from modules.datagen.agents.skills.identity import UpdateOrCreateAgent


def agent_for(task: ThinkingTask) -> type[ThinkingAgent]:
    return {
        ThinkingTask.UPDATE_OR_CREATE: UpdateOrCreateAgent,
        ThinkingTask.SINGLE_OR_BULK: SingleOrBulkAgent,
        ThinkingTask.TEMPORAL: TemporalAgent,
        ThinkingTask.FIDELITY: FidelityAgent,
    }[task]
