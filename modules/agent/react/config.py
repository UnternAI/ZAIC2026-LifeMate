"""Engine limits and decoding knobs. Contract-specific settings extend this class (see modules.agent.v9.contract)."""
from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class ReactConfig:
    thinking: bool = True
    think_budget: int = 1024
    action_budget: int = 512
    loop_detect: tuple | None = (12, 4, 512)
    max_rounds: int = 8
    max_calls: int = 10
    max_schema_errors: int = 3
    max_model_len: int = 16384
    deadline_s: float = 0.0
    vote_k: int = 1
    vote_budget: int = 2500
    invalidate_reads: bool = False
    sample_token_cap: int = 0
    capped_think: int = 128

    @property
    def max_new_tokens(self) -> int:
        return self.think_budget + self.action_budget if self.think_budget else self.action_budget

    def apply_env(self, prefix: str = "V9_") -> "ReactConfig":
        """Override limits from `<prefix><FIELD>` environment variables (unset = keep)."""
        from modules.agent.v9.env import get_env

        e = get_env if prefix in ("V9_", "V75_") else os.environ.get
        if e(prefix + "LOOP_DETECT") is not None:
            v = e(prefix + "LOOP_DETECT", "")
            self.loop_detect = None if v in ("", "off") else tuple(int(x) for x in v.split(","))
        for name in ("think_budget", "action_budget", "max_rounds", "max_calls", "vote_k", "vote_budget",
                     "sample_token_cap", "capped_think"):
            if e(prefix + name.upper()) is not None:
                setattr(self, name, int(e(prefix + name.upper())))
        if e(prefix + "DEADLINE_S") is not None:
            self.deadline_s = float(e(prefix + "DEADLINE_S"))
        if e(prefix + "INVALIDATE_READS") is not None:
            self.invalidate_reads = e(prefix + "INVALIDATE_READS", "").strip().lower() not in ("", "0", "off", "false", "no")
        return self
