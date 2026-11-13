from __future__ import annotations

from typing import Any

from .types import Episode


def backend_of(llm: Any) -> Any:
    """The model backend under the decoding wrappers (`.base` chain, bounded for mocks that have every attribute)."""
    for _ in range(16):
        if not hasattr(llm, "base"):
            break
        llm = llm.base
    return llm


class SampleMeter:
    """Snapshot of a backend's counters at the start of a sample; `delta()` is this sample's usage.
    Resets `peak_context_tokens` (telemetry) so the peak is per sample."""

    def __init__(self, backend: Any):
        self.backend = backend
        usage = getattr(backend, "usage", None)
        self.start = dict(usage) if isinstance(usage, dict) else {}
        if isinstance(getattr(backend, "peak_context_tokens", None), int):
            backend.peak_context_tokens = 0

    def delta(self) -> dict:
        usage = getattr(self.backend, "usage", None)
        if not isinstance(usage, dict):
            return {}
        return {k: v - self.start.get(k, 0) for k, v in usage.items() if isinstance(v, (int, float))}

    def peak(self) -> int | None:
        peak = getattr(self.backend, "peak_context_tokens", None)
        return peak if isinstance(peak, int) else None


def _sec(x: float | None) -> float | None:
    return None if x is None else round(x, 3)


def sample_stats(sample_id: str, ep: Episode | None, asr_s: float | None, agent_s: float, meter: SampleMeter | None,
                 crash: BaseException | None = None) -> dict:
    """One timing record. Keys are fixed so the log is easy to aggregate; unknown values are None."""
    node = ep.node_s if ep is not None else {}
    usage = meter.delta() if meter is not None else {}
    hint = ep.hint_state if ep is not None else {}
    error = ep.error if ep is not None and ep.error else (repr(crash) if crash is not None else None)
    return {
        "id": sample_id,
        "asr_s": _sec(asr_s),
        "render_s": _sec(node.get("render", 0.0)),
        "llm_s": _sec(node.get("generate", 0.0)),
        "tool_s": _sec(node.get("parse", 0.0) + node.get("act", 0.0)),
        "agent_s": _sec(agent_s),
        "rounds": ep.rounds if ep is not None else 0,
        "n_calls": ep.n_calls if ep is not None else 0,
        "schema_errors": ep.schema_errors if ep is not None else 0,
        "level": ep.level if ep is not None else 0,
        "llm_requests": usage.get("requests"),
        "generated_tokens": usage.get("generated_tokens", ep.generated_tokens if ep is not None else None),
        "capped": ep.capped if ep is not None else False,
        "date_blocks": int(ep.date_blocked) if ep is not None else 0,
        "number_blocks": int(ep.number_blocked) if ep is not None else 0,
        "read_retries": ep.read_retries if ep is not None else 0,
        "read_rewrites": ep.read_rewrites if ep is not None else 0,
        "cached_prefix_tokens": usage.get("cached_prefix_tokens"),
        "early_aborts": usage.get("early_aborts"),
        "loop_cuts": len(hint.get("loop_cut", ())),
        "forced_close": hint.get("budget_forced", 0),
        "peak_context_tokens": meter.peak() if meter is not None else None,
        "stop": ep.stop_reason.value if ep is not None and ep.stop_reason else None,
        "error": error.splitlines()[-1][:200] if error else None,
    }
