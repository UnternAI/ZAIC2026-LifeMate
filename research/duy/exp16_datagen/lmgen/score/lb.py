from __future__ import annotations

from lmgen import pins

pins.add_paths()

from lifemate.lb_score import score_sample_lb

__all__ = ["score_sample_lb"]
