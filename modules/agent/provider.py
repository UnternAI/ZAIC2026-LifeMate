"""Docker entrypoint (`AGENT=modules.agent.provider:ProviderAgent`): the agent fed by attached `user_speech` blocks or
an ASR provider (`ASR_PROVIDER=module:Class`). Same engine, contract and backend as V9Agent. Never creates a ToolEnv."""
import importlib
import os
from pathlib import Path

from .react.speech import SuppliedThenProvider, public_input, supplied_speech
from .v9.agent import REPO_ROOT, V9Agent

OFFLINE_FLAGS = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE")


class ProviderAgent(V9Agent):
    require_speech_block = True

    def setup(self, split):
        for name in OFFLINE_FLAGS:
            os.environ[name] = "1"
        super().setup(split)

    @property
    def asr(self):
        return self.speech.provider if isinstance(self.speech, SuppliedThenProvider) else None

    @asr.setter
    def asr(self, provider):
        self.speech = SuppliedThenProvider(provider, rule_safety=self.cfg.asr_rule_safety)

    @property
    def asr_rule_safety(self) -> bool:
        return self.cfg.asr_rule_safety

    @asr_rule_safety.setter
    def asr_rule_safety(self, value: bool):
        self.cfg.asr_rule_safety = bool(value)
        if isinstance(self.speech, SuppliedThenProvider):
            self.speech.rule_safety = bool(value)

    def build_backend(self):
        """The Docker-validated in-process backend (unchanged; 0.72 leaves room for the ASR models on the GPU)."""
        from .v9.backend import LocalBackend

        model = Path(os.environ.get("LLM_MODEL") or REPO_ROOT / self.cfg.model_path)
        return LocalBackend(model, gpu_memory_utilization=float(os.environ.get("LLM_GPU_MEM", "0.72")))

    def build_speech(self, split):
        provider = None
        spec = os.environ.get("ASR_PROVIDER")
        if spec:
            mod, name = spec.split(":")
            provider_type = getattr(importlib.import_module(mod), name)
            provider = provider_type(rule_safety=True) if self.cfg.asr_rule_safety else provider_type()

            if self.cfg.speech_format is not None and hasattr(provider, "speech_format"):
                provider.speech_format = self.cfg.speech_format
            provider.setup(split)
        return SuppliedThenProvider(provider, rule_safety=self.cfg.asr_rule_safety)

    def speech_input(self, sample):
        return sample


TriV75Agent = ProviderAgent
