from __future__ import annotations

from typing import Protocol
from typing import TypeVar


from pydantic import BaseModel
from pydantic import ValidationError

from modules.datagen.contracts.core import AgentCallRecord
from modules.datagen.contracts.core import AgentError
from modules.datagen.contracts.core import AgentResult
from modules.datagen.contracts.core import ArtifactRef
from modules.datagen.contracts.core import Contract
from modules.datagen.contracts.core import Delivery
from modules.datagen.contracts.core import DispatchReceipt
from modules.datagen.contracts.core import Usage
from modules.datagen.contracts.core import VisiblePacket
from modules.datagen.contracts.core import canonical_bytes
from modules.datagen.contracts.core import canonical_hash
from modules.datagen.contracts.core import provider_schema

T = TypeVar("T", bound=BaseModel)
PacketT = TypeVar("PacketT", contravariant=True)


class AgentPort(Protocol[PacketT]):
    async def run(self, packet: PacketT, output_type: type[T]) -> AgentResult[T]: ...


class DispatchPort(Protocol):


    def start_dispatch(self, dispatch_id: str) -> DispatchReceipt: ...
    def finish_dispatch(
        self,
        dispatch_id: str,
        delivery: Delivery,
        evidence_refs: tuple[ArtifactRef, ...],
        error: AgentError | None,
    ) -> DispatchReceipt: ...
    def capture(self, record: AgentCallRecord, raw_response: bytes = b"") -> None: ...


class OpenAIAdapter:


    capabilities = AdapterCapabilities()
