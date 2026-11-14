import asyncio
from types import SimpleNamespace

from modules.datagen.contracts.authored_flow import SlotDraftGen, CheckResult, digest
from .prompts import as_json
from .station import habit_gate, t_catalog
from .review_qwen import review_async


class StationPorts:
    def __init__(self, family, provider, coordinator, *, judges=None):
        self.family, self.provider, self.coordinator = family, provider, coordinator
        self.judges = [review_async] if judges is None else list(judges)
        self.family.t_lines = t_catalog((family.root / "prompts" / family.family / "topup.md").read_text())


    async def check(self, slot):
        return await self.coordinator.submit(slot)

    async def habit(self, state):
        return habit_gate(self.family, state)
