from __future__ import annotations

import json
import time

from modules.agent.base import Agent

from .catalog import Catalog
from .config import ReactConfig
from .executor import ToolExecutor
from .loop import ReactLoop
from .speech import SpeechText, evidence_of, public_input
from .stats import SampleMeter, backend_of, sample_stats
from .types import LLM, Contract, Episode, Sample, SpeechSource


class ReactAgent(Agent):
    require_speech_block = False

    def __init__(self, cfg: ReactConfig, llm: LLM | None = None, speech: SpeechSource | None = None):
        from modules.agent.v9.env import get_env

        self.cfg = cfg
        self.llm = llm
        self.speech = speech
        self.backend = None
        self.live_asr = False
        self.catalog: Catalog = Catalog()
        self.split: str | None = None
        self.loop: ReactLoop | None = None
        self.asr_evidence_status = "legacy"
        self.trace_full = bool(get_env("V9_TRACE_FULL"))
        self.episodes: list[Episode] = []
        self.last_stats: dict | None = None


    def make_contract(self, catalog: Catalog) -> Contract:
        raise NotImplementedError

    def make_speech_text(self) -> SpeechText:
        return SpeechText(post=lambda t, item, steps: t, require_block=self.require_speech_block)

    def build_backend(self):
        """The model backend (sets nothing on self; `setup` stores it in self.backend)."""
        raise NotImplementedError

    def build_decoder(self, backend) -> LLM:
        return backend

    def build_speech(self, split: str) -> SpeechSource:
        raise NotImplementedError

    def make_executor(self, contract: Contract) -> ToolExecutor:
        return ToolExecutor(self.catalog, self.cfg, contract.internal_tools())

    def start(self, item: Sample, env, texts: dict[str, str]) -> Episode:
        return self.loop.start(item, env, texts)

    def speech_input(self, sample: dict) -> dict:

        return sample if getattr(self.speech, "reads_reference", False) is True else public_input(sample)


    def setup(self, split: str) -> None:
        self.split = split
        self.catalog = Catalog.from_split(split)
        contract = self.make_contract(self.catalog)
        if self.llm is None:
            self.backend = self.build_backend()
            self.llm = self.build_decoder(self.backend)
        if self.speech is None:
            self.speech = self.build_speech(split)
            self.live_asr = True
        executor = self.make_executor(contract)
        self.loop = ReactLoop(self.llm, contract, executor, self.cfg, trace=self.trace_full)


    def _meter(self) -> SampleMeter | None:
        try:
            return SampleMeter(self.backend if self.backend is not None else backend_of(self.llm))
        except Exception:
            return None

    def texts_for(self, sample: dict) -> dict[str, str]:
        raw = self.speech(sample)
        normalise = self.make_speech_text()
        if normalise.rule_safety:
            tracked = getattr(self.speech, "evidence", None)
            self.asr_evidence_status = tracked if isinstance(tracked, str) else evidence_of(self.speech)
        return normalise(raw, sample)

    def run(self, sample: dict, env) -> None:
        started = time.perf_counter()
        item: Sample = public_input(sample)
        telemetry = self.backend is not None and hasattr(self.backend, "peak_context_tokens")
        meter = self._meter()
        ep, asr_ms, failed, asr_s, crash = None, None, True, None, None
        try:
            texts = self.texts_for(self.speech_input(sample))
            asr_s = time.perf_counter() - started
            asr_ms = round(asr_s * 1000)
            ep = self.start(item, env, texts)
            if self.trace_full:
                self.episodes.append(ep)
            self.loop.run(ep, started)
            failed = bool(ep.error) if self.backend is not None else False
        except BaseException as exc:
            crash = exc
            raise
        finally:
            try:
                self.last_stats = sample_stats(sample["id"], ep, asr_s, time.perf_counter() - started, meter, crash)
            except Exception as exc:
                self.last_stats = {"id": sample["id"], "stats_error": repr(exc)}
            if telemetry:
                print("agent_metrics=" + json.dumps({
                    "id": sample["id"],
                    "asr_ms": asr_ms,
                    "llm_peak_context_tokens": self.backend.peak_context_tokens,
                    "failed": failed,
                    "stop": ep.stop_reason.value if ep is not None and ep.stop_reason else None,
                    "rounds": ep.rounds if ep is not None else 0,
                    "error": ep.error.splitlines()[-1][:200] if ep is not None and ep.error else None,
                }), flush=True)
