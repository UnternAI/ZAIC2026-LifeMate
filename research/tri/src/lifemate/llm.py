from __future__ import annotations

import json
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


class GoldBackend:


    def render(self, messages: list[dict], tools: list[dict], add_generation_prompt: bool = True) -> str:
        return json.dumps({"messages": messages, "tools": tools}, ensure_ascii=False)

    def count_tokens(self, text: str) -> int:
        return len(text) // 3

    def generate(self, prompts: list[str], episodes=None) -> list[str]:
        outs = []
        for ep in episodes:
            calls = ep.item["label"]["tool_calls"]
            i = getattr(ep, "_gold_i", 0)
            ep._gold_i = i + 1
            if i < len(calls):
                outs.append("<tool_call>\n" + json.dumps({"name": calls[i]["name"], "arguments": calls[i]["arguments"]},
                                                         ensure_ascii=False) + "\n</tool_call>")
            else:
                outs.append("Xong.")
        return outs


def build_backend(name: str, **kw):
    if name == "vllm":
        return VLLMBackend(**{k: v for k, v in kw.items() if k in VLLMBackend.__init__.__code__.co_varnames})
    if name == "hf":
        return HFBackend(**{k: v for k, v in kw.items() if k in HFBackend.__init__.__code__.co_varnames})
    if name == "gold":
        return GoldBackend()
    raise ValueError(name)
