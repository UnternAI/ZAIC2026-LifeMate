from collections import defaultdict, deque
from pathlib import Path

from .decoding import _ChatTemplate


def repeated_ngram(ids, n, k, window, start=0):
    occurrences = defaultdict(deque)
    for i in range(n - 1, len(ids)):
        q = occurrences[tuple(ids[i - n + 1:i + 1])]
        q.append(i - n + 1)
        while q and q[0] < i - window + 1:
            q.popleft()
        if i >= start and len(q) >= k:
            return dict(detected_at=i + 1, repeat_start=q[0], kth_start=q[-1], n=n, k=k, w=window)
    return None


class LocalBackend(_ChatTemplate):
    def __init__(self, model, seed=0, gpu_memory_utilization=0.72):
        from vllm import LLM

        model = Path(model).resolve()
        if not (model / "config.json").is_file() or (model / "adapter_config.json").exists():
            raise ValueError(f"Expected a standalone merged model: {model}")
        self.llm = LLM(model=str(model), tokenizer=str(model), max_model_len=16384,
                       gpu_memory_utilization=gpu_memory_utilization,
                       tensor_parallel_size=1, seed=seed, max_num_seqs=1)
        self.tok = self.llm.get_tokenizer()
        self.thinking, self.workers, self.seed = True, 1, seed
        self.body = {"max_tokens": 1536}

    def _generate(self, prompt, max_tokens, stop=None):
        from vllm import SamplingParams

        room = 16384 - self.count_tokens(prompt)
        if room <= 0:
            raise ValueError("Prompt exhausted the 16,384-token context")
        params = SamplingParams(temperature=0, seed=self.seed, max_tokens=min(max_tokens, room),
                                skip_special_tokens=False, stop=stop,
                                include_stop_str_in_output=True)
        return self.llm.generate([prompt], params, use_tqdm=False)[0].outputs[0]

    def _one_stop(self, prompt, max_tokens, stop):
        out = self._generate(prompt, max_tokens, stop)
        return out.text, out.finish_reason

    def _one_stream_loop(self, prompt, max_tokens, n, k, w, stop=None, hist=None):


        out = self._generate(prompt, max_tokens, stop)
        history = list(hist or [])
        ids = history + list(out.token_ids)
        loop = repeated_ngram(ids, n, k, w, start=len(history))
        if loop:
            generated = ids[len(history):loop["detected_at"]]
            text = self.tok.decode(generated, skip_special_tokens=False)
            if "</think>" in text:
                loop = None
            else:
                return {"text": text, "ids": ids[:loop["detected_at"]], "loop": loop}
        return {"text": out.text, "ids": ids, "loop": None}

    def generate_capped(self, prompts, max_tokens):
        return [self._generate(p, max_tokens).text for p in prompts]

    def generate(self, prompts, episodes=None):
        return self.generate_capped(prompts, self.body["max_tokens"])
