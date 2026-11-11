from __future__ import annotations

import collections
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

from modules.llm.chat import ChatTemplate

from modules.agent.react.speech import user_audio_paths

from .agent import REPO_ROOT, V75Agent
from .contract import decoder


def load_tokenizer(path: str):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(path)


class RemoteBackend(ChatTemplate):


    def _one(self, prompt: str, max_tokens: int | None = None) -> str:
        body = {**self.body, "prompt": prompt, **({"max_tokens": max_tokens} if max_tokens else {})}
        for attempt in range(4):
            try:
                r = self.session.post(self.url, json=body, timeout=self.timeout)
                r.raise_for_status()
                return r.json()["choices"][0]["text"]
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(5 * (attempt + 1))

    def generate(self, prompts: list[str], episodes=None) -> list[str]:
        with ThreadPoolExecutor(self.workers) as ex:
            return list(ex.map(self._one, prompts))


    def generate_capped(self, prompts: list[str], max_tokens: int) -> list[str]:
        with ThreadPoolExecutor(self.workers) as ex:
            return list(ex.map(lambda p: self._one(p, max_tokens), prompts))


    def generate_capped_loop(self, prompts: list[str], max_tokens: int, n: int, k: int, w: int) -> list[dict]:
        with ThreadPoolExecutor(self.workers) as ex:
            return list(ex.map(lambda p: self._one_stream_loop(p, max_tokens, n, k, w), prompts))


class GoldBackend(ChatTemplate):


    def __init__(self, tok=None, thinking: bool = True, labels: dict | None = None):
        self.tok, self.thinking, self.labels = tok, thinking, labels or {}

    def render(self, messages: list[dict], tools: list[dict], add_generation_prompt: bool = True) -> str:
        if self.tok is not None:
            return super().render(messages, tools, add_generation_prompt)
        return json.dumps({"messages": messages, "tools": tools}, ensure_ascii=False)

    def count_tokens(self, text: str) -> int:
        return super().count_tokens(text) if self.tok is not None else len(text) // 3


class ReplayBackend(ChatTemplate):


    def __init__(self, tok, rounds: dict[str, list[dict]], thinking: bool = True):
        self.tok, self.thinking, self.rounds = tok, thinking, rounds
        self.prompts: dict[str, list[str]] = collections.defaultdict(list)

    def generate(self, prompts: list[str], episodes=None) -> list[str]:
        outs = []
        for p, ep in zip(prompts, episodes):
            sid = ep.item["id"]
            i = len(self.prompts[sid])
            self.prompts[sid].append(p)
            rs = self.rounds.get(sid, [])
            outs.append(rs[i]["output"] if i < len(rs) else "")
        return outs


def load_asr_cache(paths: str) -> dict[str | tuple[str, str], str]:

    out = {}
    for p in (s.strip() for s in paths.split(",") if s.strip()):
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if "user_speech" in r:
                        out[(str(r["id"]), r["audio"])] = r["user_speech"]
                    else:
                        out[r["audio"]] = r["text"]
    return out


def cache_lookup(cache: dict[str | tuple[str, str], str], sample: dict) -> dict[str, str]:
    out = {}
    for audio in user_audio_paths(sample):
        text = cache.get((str(sample["id"]), audio), cache.get(audio))
        if text is not None:
            out[audio] = text
    return out


class LocalEvalAgent(V75Agent):


    def setup(self, split):
        if self.transcriber is None and (os.environ.get("V75_TEXT") == "gold" or os.environ.get("V75_ASR_CACHE")):
            if self.cfg.asr_rule_safety and os.environ.get("V75_ASR_CACHE"):
                raise ValueError("Legacy V75_ASR_CACHE cannot verify raw evidence; use a safe live ASR transcriber")
            self.transcriber = local_transcriber(split)
        if self.llm is None:
            self.llm = self.remote_llm()
        super().setup(split)
