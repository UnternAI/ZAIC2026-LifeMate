from __future__ import annotations

from typing import Any, Mapping

from .catalog import Catalog
from .config import ReactConfig
from .types import ASK_TOOL, Episode, InternalTool, StopReason, ToolCall

REPEATED_READ_NOTE = "Lời gọi này đã thực hiện trước đó, không gọi lại."
SCHEMA_ERROR = "CHƯA THỰC THI — sai schema: {error}. Sửa tham số theo schema hoặc bỏ qua."


class ToolExecutor:
    def __init__(self, catalog: Catalog, cfg: ReactConfig, internal: Mapping[str, InternalTool] | None = None,
                 policy=None):
        self.catalog, self.cfg, self.internal = catalog, cfg, dict(internal or {})
        self.policy = policy

    def execute(self, ep: Episode, call: ToolCall) -> Any:
        handler = self.internal.get(call.name)
        if handler is not None:
            ep.internal_calls[call.name] = ep.internal_calls.get(call.name, 0) + 1
            return handler(ep, call.arguments)

        kind = self.catalog.kind(call.name)
        is_read = kind == "read"
        key = call.key()
        if is_read and key in ep.seen:
            return {"ok": True, "note": REPEATED_READ_NOTE, "previous_result": ep.seen[key]}

        verdict = ep.env.validate(call.name, call.arguments)
        if not verdict["ok"]:
            ep.schema_errors += 1
            if ep.schema_errors >= self.cfg.max_schema_errors:
                ep.finish(StopReason.SCHEMA_ERRORS)
            return {"ok": False, "error": SCHEMA_ERROR.format(error=verdict["error"])}

        if self.policy is not None:
            blocked = self.policy.before_call(ep, call)
            if blocked is not None:
                return blocked
        result = ep.env.call(call.name, call.arguments)
        ep.n_calls += 1
        if is_read:
            ep.seen[key] = result
            if self.policy is not None:
                result = self.policy.after_read(ep, call, result)
        elif kind == "write" and self.cfg.invalidate_reads and not _failed(result):
            self.forget_app_reads(ep, call.name)
        if call.name == ASK_TOOL:
            ep.finish(StopReason.ASKED)
        elif ep.n_calls >= self.cfg.max_calls:
            ep.finish(StopReason.MAX_CALLS)
        return result

    def forget_app_reads(self, ep: Episode, tool: str) -> None:
        """Drop the cached reads of the app that owns `tool`. A cache key is the tool name followed by its JSON arguments
        (`ToolCall.key`), so a key belongs to tool `t` exactly when it starts with `t + "{"`."""
        tools = self.app_tools(ep, tool)
        ep.seen = {k: v for k, v in ep.seen.items() if not any(k.startswith(t + "{") for t in tools)}

    def app_tools(self, ep: Episode, tool: str) -> set[str]:
        """Tools of the app that owns `tool`: the sample's `installed_apps` first, then the catalog's `app_info`."""
        for app in ((ep.item.get("context") or {}).get("installed_apps") or {}).values():
            if tool in (app.get("tools") or ()):
                return set(app["tools"])
        app_id = self.catalog.get(tool, {}).get("app_info", {}).get("id")
        if app_id is None:
            return {tool}
        return {name for name, spec in self.catalog.items() if spec.get("app_info", {}).get("id") == app_id}


def _failed(result: Any) -> bool:
    """A write the env reports as failed (`{"ok": false, ...}`) changed no state, so the cached reads stay valid."""
    return isinstance(result, dict) and result.get("ok") is False
