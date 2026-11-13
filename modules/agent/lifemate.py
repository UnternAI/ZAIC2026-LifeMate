from __future__ import annotations

import os

from .tri_v75 import TriV75Agent
from .v75 import V75Agent, V75Config


def asr_provider_from_env() -> str | None:
    return os.environ.get("ASR_PROVIDER", "").strip() or None


def runtime_from_env() -> str:
    name = os.environ.get("LIFEMATE_RUNTIME", "shared").strip().lower() or "shared"
    if name not in ("shared", "tri"):
        raise ValueError(f"LIFEMATE_RUNTIME must be shared or tri, got {name!r}")
    return name


class LifeMateAgent(TriV75Agent):


    def __init__(self, cfg: V75Config | None = None, llm=None, transcriber=None):
        super().__init__(cfg, llm=llm, transcriber=transcriber)
        self.asr_provider = asr_provider_from_env()
        self.runtime_name = runtime_from_env()

    @property
    def runtime(self) -> type[V75Agent]:
        """The agent class whose runtime hooks this sample path uses."""
        return TriV75Agent if self.runtime_name == "tri" else V75Agent

    @property
    def require_speech_block(self) -> bool:
        return self.runtime.require_speech_block

    def setup(self, split: str) -> None:
        self.asr_provider = asr_provider_from_env()
        self.runtime_name = runtime_from_env()
        self.runtime.setup(self, split)

    def build_backend(self):
        return self.runtime.build_backend(self)

    def build_speech(self, split: str):
        return self.runtime.build_speech(self, split)

    def speech_input(self, sample: dict) -> dict:
        return self.runtime.speech_input(self, sample)


LifeMateConfig = V75Config

__all__ = ["LifeMateAgent", "LifeMateConfig", "asr_provider_from_env"]
