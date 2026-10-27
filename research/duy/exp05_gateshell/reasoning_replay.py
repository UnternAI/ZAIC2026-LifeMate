from __future__ import annotations

import threading

import gs_common
import tau2.utils.llm_utils as llm_utils
from tau2.data_model.message import AssistantMessage

import budget
import gs_episode
from gs_agent import TurnHook
from gs_registry import flags, hook

_ORIG = llm_utils.to_litellm_messages
_LOCK = threading.Lock()
_ON = False


def reasoning_field(msg: AssistantMessage) -> str:
    raw = ((((msg.raw_data or {}).get("choices") or [{}])[0] or {}).get("message")) or {}
    r = raw.get("reasoning_content") or raw.get("reasoning") or (raw.get("provider_specific_fields") or {}).get(
        "reasoning_content")
    return r if isinstance(r, str) and r.strip() else ""


def to_litellm_messages_with_reasoning(messages: list) -> list[dict]:
    out = []
    for m in messages:
        ds = _ORIG([m])
        if isinstance(m, AssistantMessage) and len(ds) == 1:
            r = reasoning_field(m)
            if r:
                ds[0]["reasoning"] = r
        out.extend(ds)
    return out


def install() -> None:
    global _ON
    with _LOCK:
        if not _ON:
            llm_utils.to_litellm_messages = to_litellm_messages_with_reasoning
            budget.to_litellm_messages = to_litellm_messages_with_reasoning
            gs_episode.to_litellm_messages = to_litellm_messages_with_reasoning
            _ON = True


@flags
def _replay_flags(ap):
    ap.add_argument("--replay-reasoning", action="store_true",
                    help="send earlier rounds' thinking back as assistant `reasoning` within the episode (exp08 "
                         "openai_agents behaviour)")


@hook
class ReplayReasoning(TurnHook):
    name = "replay_reasoning"
    order = 30

    @classmethod
    def enabled(cls, args) -> bool:
        return bool(getattr(args, "replay_reasoning", False))

    def before(self, agent, req):
        install()
        req.info["replay_reasoning"] = sum(isinstance(m, AssistantMessage) and bool(reasoning_field(m))
                                           for m in req.messages)
        return None
