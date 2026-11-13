"""Default-off v7.5 write checks and empty-read retries, shared by every ReAct entrypoint.

Validation stays with ToolExecutor. These policies never create another environment and all retry calls count.
"""
from __future__ import annotations

import json

from modules.agent.react.types import Episode, ToolCall

READ_RETRY_HEADROOM = 2


class ToolExecutionPolicy:
    def __init__(self, catalog, cfg):
        self.catalog, self.cfg = catalog, cfg

    def before_call(self, ep: Episode, call: ToolCall):
        cfg = self.cfg
        check_date = cfg.date_check and not ep.date_blocked
        check_number = cfg.number_check and not ep.number_blocked
        spec = self.catalog.get(call.name, {})
        cap = cfg.sample_token_cap
        can_resend = ep.rounds < cfg.max_rounds and not (cap and ep.generated_tokens > cap + cfg.action_budget)
        if not (check_date or check_number) or spec.get("kind") != "write" or not can_resend:
            return None
        from .support import conflict_message, date_conflicts, number_conflicts, number_message
        from .prompt import system_prompt
        from .temporal_ir import now_from_prompt

        past = [json.dumps(r, ensure_ascii=False) for h in ep.item.get("history", []) if h.get("role") != "user"
                for r in h.get("tool_results") or []]
        evidence = "\n".join(past + [m["content"] for m in ep.messages if m["role"] == "tool"])
        if check_date:
            now = now_from_prompt(system_prompt(ep.item, "", "", cfg.rules))
            conflicts = date_conflicts(ep.query, now, spec, call.arguments, evidence=evidence)
            if conflicts:
                ep.date_blocked = True
                return {"ok": False, "error": conflict_message(conflicts)}
        if check_number:
            conflicts = number_conflicts(ep.query, spec, call.arguments, evidence=evidence)
            if conflicts:
                ep.number_blocked = True
                return {"ok": False, "error": number_message(conflicts)}
        return None

    def after_read(self, ep: Episode, call: ToolCall, result):
        if not self.cfg.read_retry:
            return result
        from .support import is_empty_result, relaxed_queries

        if not is_empty_result(result):
            return result
        for candidate in relaxed_queries(self.catalog.get(call.name, {}), call.arguments, ep.query):
            if ep.n_calls + 1 > self.cfg.max_calls - READ_RETRY_HEADROOM:
                break
            key = ToolCall(call.name, candidate).key()
            if key in ep.seen or not ep.env.validate(call.name, candidate)["ok"]:
                continue
            got = ep.env.call(call.name, candidate)
            ep.n_calls += 1
            ep.read_retries += 1
            failed = isinstance(got, dict) and (got.get("ok") is False or bool(got.get("error")))
            if not failed and not is_empty_result(got):
                ep.seen[key] = got
                ep.read_rewrites += 1


                assistant = next(m for m in reversed(ep.messages) if m["role"] == "assistant")
                for entry in assistant.get("tool_calls", []):
                    function = entry["function"]
                    if function["name"] == call.name and function["arguments"] is call.arguments:
                        function["arguments"] = candidate
                        break
                return got
        return result


V75ExecutionPolicy = ToolExecutionPolicy
