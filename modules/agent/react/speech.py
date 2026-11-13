"""Speech inputs: what the agent may see of a sample, and how ASR output becomes the text of each user turn."""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Callable

from .types import Sample, SpeechSource

VISIBLE_TURN_FIELDS = ("role", "audio", "text", "tool_calls", "tool_results")


def public_input(sample: dict) -> Sample:
    """Allowlist of inference-visible fields (labels, reference transcripts and state never pass)."""
    item = {k: copy.deepcopy(sample[k]) for k in ("id", "audio", "context")}
    item["history"] = [{k: copy.deepcopy(h[k]) for k in VISIBLE_TURN_FIELDS if k in h} for h in sample.get("history", [])]
    return item


def user_audio_paths(item: dict) -> list[str]:
    """Audio of every user turn: history first, the final request last."""
    return [h["audio"] for h in item.get("history", []) if h.get("role") == "user" and h.get("audio")] + [item["audio"]]


def supplied_speech(sample: dict) -> dict[str, str]:
    """`user_speech` blocks already attached to the sample (batch ASR). Never falls back to reference text."""
    out = {}
    for turn in [*sample.get("history", []), sample]:
        if turn.get("audio") and isinstance(turn.get("user_speech"), str):
            out[turn["audio"]] = turn["user_speech"]
    return out


def is_speech_block(text: Any) -> bool:
    return isinstance(text, str) and text.lstrip().startswith("<user_speech") and "</user_speech>" in text


@dataclass
class SpeechText:
    """Normalise raw ASR text per sample. `rule_safety` keeps raw evidence; otherwise `post_steps` run (v7.5: lam, kem,
    email, variants). `evidence` records whether the raw evidence is verifiable."""
    post: Callable[[str, dict, tuple], str]
    post_steps: tuple = ()
    rule_safety: bool = False
    require_block: bool = False

    def __call__(self, raw: dict[str, str], item: Sample) -> dict[str, str]:
        paths = user_audio_paths(item)
        if self.require_block:
            bad = [p for p in paths if not is_speech_block(raw.get(p))]
            if bad:
                raise ValueError(f"ASR must provide a user_speech block for {bad[0]}")
        missing = [p for p in paths if not isinstance(raw.get(p), str)]
        if missing:
            raise ValueError(f"thiếu transcript cho {len(missing)} audio của mẫu {item['id']}")
        out = {p: raw[p] for p in paths}
        if self.rule_safety:
            from modules.asr.rule_safety import safe_text

            return {p: safe_text(t) for p, t in out.items()}
        if self.post_steps:
            return {p: self.post(t, item, self.post_steps) for p, t in out.items()}
        return out


def evidence_of(source: SpeechSource | Any) -> str:
    return ("raw_preserving_v1" if getattr(source, "asr_evidence_format", None) == "raw_preserving_v1"
            else "unverified_custom_transcriber")


class SuppliedThenProvider:
    """Speech source of the Docker entrypoint: attached blocks first, the ASR provider (`ASR_PROVIDER`) for the rest."""

    def __init__(self, provider=None, rule_safety: bool = False):
        self.provider, self.rule_safety = provider, rule_safety
        self.evidence = "legacy"

    def __call__(self, sample: dict) -> dict[str, str]:
        item = public_input(sample)
        texts = supplied_speech(sample)
        if self.rule_safety:
            self.evidence = "unverified_supplied_speech"
        if set(user_audio_paths(item)) - texts.keys():
            if self.provider is None:
                raise ValueError("Attach user_speech to every user turn, or set ASR_PROVIDER=module:Class for live ASR")
            had_supplied = bool(texts)
            texts.update(self.provider.transcribe(item))
            if self.rule_safety and not had_supplied:
                self.evidence = evidence_of(self.provider)
        return texts
