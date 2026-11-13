from __future__ import annotations

import os
import sys
from pathlib import Path

from modules.agent.react import ReactAgent, SpeechText
from modules.agent.react.speech import user_audio_paths

from .contract import V9Config, AgentContract, decoder
from .env import get_env

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL = REPO_ROOT / V9Config().model_path
_FORMAT_WARNED: list[str] = []

from .prompt import RULES_SPEECH_FORMAT, speech_format_mismatch


def profile_mismatches(cfg: V9Config) -> list[str]:

    out = []
    if RULES_SPEECH_FORMAT.get(cfg.rules) == "agree_or_dual_v1":
        if cfg.speech_placebo:
            out.append(f"rules {cfg.rules!r}: SFT has no speech.verify tool, set V9_SPEECH_PLACEBO=0")
        if cfg.asr_post:
            out.append(f"rules {cfg.rules!r}: SFT speech blocks are not post-processed, asr_post={','.join(cfg.asr_post)} "
                       "changes ~3.7% of them (V9_ASR_POST=off for parity)")
    return out


class V9Agent(ReactAgent):
    """Scored agent used by the packaged CLI and notebook. Live ASR and local weights unless injected."""

    def __init__(self, cfg: V9Config | None = None, llm=None, transcriber=None):
        super().__init__(cfg or V9Config.from_env(), llm=llm, speech=transcriber)


    @property
    def transcriber(self):
        return self.speech

    @transcriber.setter
    def transcriber(self, value):
        self.speech = value

    def make_contract(self, catalog):
        return AgentContract(catalog, self.cfg)

    def make_executor(self, contract):
        from modules.agent.react import ToolExecutor
        from .execution import ToolExecutionPolicy

        return ToolExecutor(self.catalog, self.cfg, contract.internal_tools(),
                            policy=ToolExecutionPolicy(self.catalog, self.cfg))


    def start(self, item: dict, env, texts: dict[str, str]):
        if not _FORMAT_WARNED:
            _FORMAT_WARNED.append(self.cfg.rules)
            for why in [speech_format_mismatch(self.cfg.rules, texts[item["audio"]])] + profile_mismatches(self.cfg):
                if why:
                    print(f"[agent] WARNING: {why}", file=sys.stderr, flush=True)
        return self.loop.start(item, env, texts)

    def messages(self, ep, level: int = 0) -> tuple[list[dict], list[dict]]:
        contract = self.loop.contract
        return contract.messages(ep, level), contract.tools(ep, level)

    def make_speech_text(self) -> SpeechText:
        from .asr_post import post

        return SpeechText(post=lambda t, item, steps: post(t, item, steps=steps), post_steps=tuple(self.cfg.asr_post),
                          rule_safety=self.cfg.asr_rule_safety, require_block=self.require_speech_block)

    def build_backend(self):
        from modules.llm.vllm_local import LocalBackend

        model = Path(os.environ.get("LLM_MODEL") or REPO_ROOT / self.cfg.model_path)
        return LocalBackend(model, self.cfg.max_model_len, self.cfg.max_new_tokens, self.cfg.thinking,
                            seed=int(get_env("V9_SEED", "0")))

    def build_decoder(self, backend):
        return decoder(backend, self.cfg)

    def build_speech(self, split: str):
        from modules.asr import transcriber_for_split

        options = {}
        if self.cfg.asr_rule_safety:
            options["rule_safety"] = True
        if self.cfg.speech_format is not None:
            options["speech_format"] = self.cfg.speech_format
        return transcriber_for_split(split, **options)


V75Agent = V9Agent
V75Config = V9Config
