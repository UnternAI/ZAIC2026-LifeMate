"""Act: turn one parsed tool call into an observation without ever sending an invalid call to the ToolEnv.

Every call that reaches the ToolEnv is scored, so the order is fixed:
internal tool -> repeated read (answered from memory) -> validate -> execute.
"""
from __future__ import annotations

from typing import Any, Mapping

from .catalog import Catalog
from .config import ReactConfig
from .types import ASK_TOOL, Episode, InternalTool, StopReason, ToolCall

REPEATED_READ_NOTE = "Lời gọi này đã thực hiện trước đó, không gọi lại."
SCHEMA_ERROR = "CHƯA THỰC THI — sai schema: {error}. Sửa tham số theo schema hoặc bỏ qua."


class ToolExecutor:
    def __init__(self, catalog: Catalog, cfg: ReactConfig, internal: Mapping[str, InternalTool] | None = None):
        self.catalog, self.cfg, self.internal = catalog, cfg, dict(internal or {})

    def execute(self, ep: Episode, call: ToolCall) -> Any:
        handler = self.internal.get(call.name)
        if handler is not None:
            ep.internal_calls[call.name] = ep.internal_calls.get(call.name, 0) + 1
            return handler(ep, call.arguments)

        is_read = self.catalog.kind(call.name) == "read"
        key = call.key()
        if is_read and key in ep.seen:
            return {"ok": True, "note": REPEATED_READ_NOTE, "previous_result": ep.seen[key]}

        verdict = ep.env.validate(call.name, call.arguments)
        if not verdict["ok"]:
            ep.schema_errors += 1
            if ep.schema_errors >= self.cfg.max_schema_errors:
                ep.finish(StopReason.SCHEMA_ERRORS)
            return {"ok": False, "error": SCHEMA_ERROR.format(error=verdict["error"])}

        result = ep.env.call(call.name, call.arguments)
        ep.n_calls += 1
        if is_read:
            ep.seen[key] = result
        if call.name == ASK_TOOL:
            ep.finish(StopReason.ASKED)
        elif ep.n_calls >= self.cfg.max_calls:
            ep.finish(StopReason.MAX_CALLS)
        return result
