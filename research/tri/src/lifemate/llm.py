from __future__ import annotations

import json
import time
from pathlib import Path


def has_vision(model: str) -> bool:

    cfg = Path(model) / "config.json"
    if cfg.is_file():
        return "vision_config" in json.loads(cfg.read_text(encoding="utf-8"))
    try:
        from transformers import AutoConfig
        return hasattr(AutoConfig.from_pretrained(model), "vision_config")
    except Exception:
        return False


class _ChatTemplate:


    tok = None
    thinking = False

    def render(self, messages: list[dict], tools: list[dict], add_generation_prompt: bool = True) -> str:
        kw = dict(tools=tools, add_generation_prompt=add_generation_prompt, tokenize=False)
        try:
            return self.tok.apply_chat_template(messages, enable_thinking=self.thinking, **kw)
        except TypeError:
            return self.tok.apply_chat_template(messages, **kw)

    def count_tokens(self, text: str) -> int:
        return len(self.tok(text, add_special_tokens=False)["input_ids"])


class TokenizerOnly(_ChatTemplate):


    def __init__(self, model: str, thinking: bool = False):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model)
        self.thinking = thinking


class VLLMBackend(_ChatTemplate):
    def __init__(self, model: str, max_model_len: int = 16384, max_new_tokens: int = 512, gpu_memory_utilization: float = 0.85,
                 quantization: str | None = None, tensor_parallel_size: int = 1, seed: int = 0, thinking: bool = False):
        from vllm import LLM, SamplingParams

        kw = {}
        if has_vision(model):
            kw["limit_mm_per_prompt"] = {"image": 0, "video": 0}
        self.llm = LLM(model=model, max_model_len=max_model_len, gpu_memory_utilization=gpu_memory_utilization,
                       quantization=quantization, tensor_parallel_size=tensor_parallel_size, seed=seed, **kw)
        self.tok = self.llm.get_tokenizer()
        self.thinking = thinking
        self.params = SamplingParams(temperature=0.0, max_tokens=max_new_tokens, seed=seed, skip_special_tokens=False)

    def generate(self, prompts: list[str], episodes=None) -> list[str]:
        outs = self.llm.generate(prompts, self.params, use_tqdm=False)
        return [o.outputs[0].text for o in outs]

    def generate_capped(self, prompts: list[str], max_tokens: int) -> list[str]:

        from vllm import SamplingParams
        p = SamplingParams(temperature=0.0, max_tokens=max_tokens, seed=self.params.seed, skip_special_tokens=False)
        return [o.outputs[0].text for o in self.llm.generate(prompts, p, use_tqdm=False)]


class HFBackend(_ChatTemplate):
    def __init__(self, model: str, max_new_tokens: int = 512, load_4bit: bool = False, seed: int = 0, thinking: bool = False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.manual_seed(seed)
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model)
        kw = dict(torch_dtype="auto", device_map="auto")
        if load_4bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                                                           bnb_4bit_quant_type="nf4")
        self.model = AutoModelForCausalLM.from_pretrained(model, **kw).eval()
        self.max_new_tokens = max_new_tokens
        self.thinking = thinking

    def generate(self, prompts: list[str], episodes=None) -> list[str]:
        outs = []
        for p in prompts:
            ids = self.tok(p, return_tensors="pt", add_special_tokens=False).to(self.model.device)
            with self.torch.inference_mode():
                gen = self.model.generate(**ids, max_new_tokens=self.max_new_tokens, do_sample=False,
                                          pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
            outs.append(self.tok.decode(gen[0, ids["input_ids"].shape[1]:], skip_special_tokens=False))
        return outs


class RemoteBackend(_ChatTemplate):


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
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(self.workers) as ex:
            return list(ex.map(self._one, prompts))


    def generate_capped(self, prompts: list[str], max_tokens: int) -> list[str]:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(self.workers) as ex:
            return list(ex.map(lambda p: self._one(p, max_tokens), prompts))

    def _one_lp(self, prompt: str, top: int) -> tuple[str, dict]:

        for attempt in range(4):
            try:
                r = self.session.post(self.url, json={**self.body, "prompt": prompt, "logprobs": top}, timeout=self.timeout)
                r.raise_for_status()
                ch = r.json()["choices"][0]
                return ch["text"], ch.get("logprobs") or {}
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(5 * (attempt + 1))

    def generate_with_logprobs(self, prompts: list[str], top: int = 5) -> list[tuple[str, dict]]:

        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(self.workers) as ex:
            return list(ex.map(lambda p: self._one_lp(p, top), prompts))


    def generate_capped_tok(self, prompts: list[str], max_tokens: int) -> list[dict]:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(self.workers) as ex:
            return list(ex.map(lambda p: self._one_tok(p, max_tokens), prompts))


    def generate_capped_loop(self, prompts: list[str], max_tokens: int, n: int, k: int, w: int) -> list[dict]:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(self.workers) as ex:
            return list(ex.map(lambda p: self._one_stream_loop(p, max_tokens, n, k, w), prompts))


THINK_CLOSE = "\n</think>\n\n"


class TemporalIR:


    def render(self, *a, **k):
        return self.base.render(*a, **k)

    def count_tokens(self, text: str) -> int:
        return self.base.count_tokens(text)


    def generate_capped(self, prompts: list[str], max_tokens: int) -> list[str]:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(self.base.workers) as ex:
            return list(ex.map(lambda p: self._one(p, max_tokens), prompts))


    def generate_capped_loop(self, prompts: list[str], max_tokens: int, n: int, k: int, w: int) -> list[dict]:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(self.base.workers) as ex:
            return list(ex.map(lambda p: self._one_loop(p, max_tokens, n, k, w), prompts))

    def generate(self, prompts: list[str], episodes=None) -> list[str]:
        return self.generate_capped(prompts, self.base.body["max_tokens"])


class BudgetForcing:


    def render(self, *a, **k):
        return self.base.render(*a, **k)

    def count_tokens(self, text: str) -> int:
        return self.base.count_tokens(text)

    def generate(self, prompts: list[str], episodes=None) -> list[str]:
        if self.record:
            first = self.base.generate_capped_tok(prompts, self.think_budget)
            outs = [r["text"] for r in first]
            self.last_pieces = [[{"ctx": "", **r}] for r in first]
        elif self.loop:
            first = self.base.generate_capped_loop(prompts, self.think_budget, *self.loop)
            outs = [r["text"] for r in first]
        else:
            outs = self.base.generate_capped(prompts, self.think_budget)
        redo = []
        for i, (p, o) in enumerate(zip(prompts, outs)):
            self.stats["rounds"] += 1
            if not p.endswith("<think>\n"):
                continue
            lp = first[i]["loop"] if self.loop else None
            if lp is not None and "</think>" in self.tok.decode(first[i]["ids"][:lp["detected_at"]]):
                lp = None
            if lp is not None:
                cut = lp["kth_start"] if self.loop_cut == "kth" else lp["repeat_start"]
                pre = self.tok.decode(first[i]["ids"][:cut]).rstrip()
                redo.append((i, pre + THINK_CLOSE))
                self.stats["loop_cut"] += 1
                if episodes is not None and i < len(episodes):
                    episodes[i].hint_state.setdefault("loop_cut", []).append({**lp, "cut_at": cut, "mode": self.loop_cut})
                continue
            if "</think>" not in o:
                redo.append((i, o.rstrip() + THINK_CLOSE))
                self.stats["forced_close"] += 1
                if episodes is not None and i < len(episodes):
                    episodes[i].hint_state["budget_forced"] = episodes[i].hint_state.get("budget_forced", 0) + 1
            elif self.count_tokens(o) >= self.think_budget - 1:
                redo.append((i, o))
                self.stats["action_continue"] += 1
        if redo:
            if self.record:
                rs = self.base.generate_capped_tok([prompts[i] + pre for i, pre in redo], self.action_budget)
                for (i, pre), r in zip(redo, rs):
                    self.last_pieces[i].append({"ctx": pre, **r})
                conts = [r["text"] for r in rs]
            else:
                conts = self.base.generate_capped([prompts[i] + pre for i, pre in redo], self.action_budget)
            for (i, pre), c in zip(redo, conts):
                outs[i] = pre + c
        return outs


class GoldBackend:


    def render(self, messages: list[dict], tools: list[dict], add_generation_prompt: bool = True) -> str:
        return json.dumps({"messages": messages, "tools": tools}, ensure_ascii=False)

    def count_tokens(self, text: str) -> int:
        return len(text) // 3


def build_backend(name: str, **kw):
    if name == "vllm":
        return VLLMBackend(**{k: v for k, v in kw.items() if k in VLLMBackend.__init__.__code__.co_varnames})
    if name == "hf":
        return HFBackend(**{k: v for k, v in kw.items() if k in HFBackend.__init__.__code__.co_varnames})
    if name == "remote":
        return RemoteBackend(**{k: v for k, v in kw.items() if k in RemoteBackend.__init__.__code__.co_varnames})
    if name == "gold":
        return GoldBackend()
    raise ValueError(name)
