from __future__ import annotations

import os

from .provider import ProviderAgent
from .v9 import V9Agent, V9Config


def asr_provider_from_env() -> str | None:
    return os.environ.get("ASR_PROVIDER", "").strip() or None


def runtime_from_env() -> str:
    name = os.environ.get("LIFEMATE_RUNTIME", "shared").strip().lower() or "shared"
    if name not in ("shared", "provider", "tri"):
        raise ValueError(f"LIFEMATE_RUNTIME must be shared or provider (legacy alias: tri), got {name!r}")
    return name


class LifeMateAgent(ProviderAgent):
    """Packaged name; shared runtime by default, provider runtime only when explicitly selected."""

    def __init__(self, cfg: V9Config | None = None, llm=None, transcriber=None):
        super().__init__(cfg or V9Config.from_env(default_preset="aod2"), llm=llm, transcriber=transcriber)
        self.asr_provider = asr_provider_from_env()
        self.runtime_name = runtime_from_env()

    @property
    def runtime(self) -> type[V9Agent]:
        """The agent class whose runtime hooks this sample path uses."""
        return ProviderAgent if self.runtime_name in ("provider", "tri") else V9Agent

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


LifeMateConfig = V9Config

__all__ = ["LifeMateAgent", "LifeMateConfig", "asr_provider_from_env"]
