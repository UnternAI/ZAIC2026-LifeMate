from __future__ import annotations

import threading

import gs_common
from tau2.data_model.message import AssistantMessage

import gs_episode
from gs_agent import TurnHook
from gs_registry import flags, hook
from reasoning_replay import _ORIG, reasoning_field

_LOCK = threading.Lock()
_ON = False


def to_litellm_messages_keep_reasoning(messages: list) -> list[dict]:
    out = []
    for m in messages:
        ds = _ORIG([m])
        if isinstance(m, AssistantMessage) and len(ds) == 1:
            r = reasoning_field(m)
            if r:
                ds[0]["reasoning"] = r
        out.extend(ds)
    return out


def install_capture() -> None:
    global _ON
    with _LOCK:
        if not _ON:
            gs_episode.to_litellm_messages = to_litellm_messages_keep_reasoning
            _ON = True


@flags
def _capture_flags(ap):
    g = ap.add_argument_group("think_capture (exp07 thinking-SFT data generation; default off)")
    g.add_argument("--save-reasoning", action="store_true", help="keep each assistant turn's thinking in saved trajectories")
    g.add_argument("--sample-temperature", type=float, help="sample planner turns at this temperature (data generation only)")
    g.add_argument("--sample-seed", type=int, default=1, help="per-request seed used with --sample-temperature")


@hook
class SaveReasoning(TurnHook):
    name = "save_reasoning"
    order = 31

    @classmethod
    def enabled(cls, args) -> bool:
        return bool(getattr(args, "save_reasoning", False))

    def before(self, agent, req):
        install_capture()
        return None
