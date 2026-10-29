from __future__ import annotations

from collections import Counter

from fmt import build_messages, call_text, parse_call, prompt_text, result_text, uses_think

MAX_STEPS = 8
ASK = "sys.ask_missing_info"


class Episode:
    def __init__(self, sample, env, catalog, texts):
        self.sample, self.env = sample, env
        hist = sample.get("history") or []
        user_texts = {i: texts(h["audio"], h) for i, h in enumerate(hist) if h["role"] == "user"}
        self.msgs = build_messages(sample, catalog, texts(sample["audio"], sample), user_texts)
        self.n_prompt = len(self.msgs)
        self.allowed = {n for app in sample["context"]["installed_apps"].values() for n in app["tools"]} | {ASK}
        self.catalog = catalog
        self.calls, self.done, self.stop = [], False, None


    def _end(self, why):
        self.done, self.stop = True, why


def gold_texts(rel, turn):

    return turn["audio_text"]


class SFTAgent:
    def __init__(self, model: str, backend: str = "vllm", lora: str | None = None, think: bool | None = None,
                 max_new_tokens: int = 384, texts=gold_texts, max_model_len: int = 16384):
        self.backend, self.texts, self.max_new = backend, texts, max_new_tokens
        self.think = uses_think(model) if think is None else think
        self.stats = Counter()
        if backend == "vllm":
            from vllm import LLM, SamplingParams
            self.llm = LLM(model=model, max_model_len=max_model_len, enable_prefix_caching=True, seed=0,
                           gpu_memory_utilization=0.85, enable_lora=bool(lora), max_lora_rank=64)
            self.sp = SamplingParams(temperature=0, max_tokens=max_new_tokens, stop=["<|im_end|>"],
                                     skip_special_tokens=False)
            self.lora = None
            if lora:
                from vllm.lora.request import LoRARequest
                self.lora = LoRARequest("sft", 1, lora)
        elif backend == "hf":
            from unsloth import FastLanguageModel
            self.model, self.tok = FastLanguageModel.from_pretrained(model_name=lora or model, max_seq_length=max_model_len,
                                                                     dtype=None, load_in_4bit=False)
            FastLanguageModel.for_inference(self.model)
            self.eos = self.tok.convert_tokens_to_ids("<|im_end|>")

    def setup(self, catalog: dict):
        self.catalog = catalog

    def _generate(self, eps: list[Episode]) -> list[str]:
        if self.backend == "gold":
            outs = []
            for e in eps:
                g = e.sample["label"]["tool_calls"]
                outs.append(call_text(g[len(e.calls)]) if len(e.calls) < len(g) else "DONE")
            return outs
        prompts = [prompt_text(e.msgs, e.n_prompt, self.think) for e in eps]
        if self.backend == "vllm":
            res = self.llm.generate(prompts, self.sp, lora_request=self.lora, use_tqdm=False)
            return [r.outputs[0].text for r in res]
        import torch
        outs = []
        for p in prompts:
            ids = self.tok(p, return_tensors="pt", add_special_tokens=False).to(self.model.device)
            with torch.no_grad():
                o = self.model.generate(**ids, max_new_tokens=self.max_new, do_sample=False, eos_token_id=self.eos)
            outs.append(self.tok.decode(o[0, ids["input_ids"].shape[1]:], skip_special_tokens=False))
        return outs

    def run_many(self, samples: list[dict], envs: list) -> list[Episode]:

        eps = [Episode(s, e, self.catalog, self.texts) for s, e in zip(samples, envs)]
        while True:
            live = [e for e in eps if not e.done]
            if not live:
                break
            for e, out in zip(live, self._generate(live)):
                e.feed(out)
        for e in eps:
            self.stats[e.stop] += 1
        return eps

    def run(self, sample: dict, env) -> None:

        self.run_many([sample], [env])
