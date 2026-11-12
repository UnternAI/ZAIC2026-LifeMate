"""In-process vLLM generation from a standalone local checkpoint."""
import contextlib
import os
from collections import defaultdict, deque
from pathlib import Path

from .chat import ChatTemplate


def repeated_ngram(ids, n, k, window, start=0):
    occurrences = defaultdict(deque)
    for i in range(n - 1, len(ids)):
        q = occurrences[tuple(ids[i - n + 1:i + 1])]
        q.append(i - n + 1)
        while q and q[0] < i - window + 1:
            q.popleft()
        if i >= start and len(q) >= k:
            return dict(detected_at=i + 1, repeat_start=q[0], kth_start=q[k - 1], n=n, k=k, w=window)
    return None


class LocalBackend(ChatTemplate):
    workers = 1

    def __init__(self, model: Path, max_model_len: int, max_new_tokens: int, thinking: bool, seed: int = 0):
        from vllm import LLM

        model = model.resolve()
        if not (model / "config.json").is_file() or (model / "adapter_config.json").exists():
            raise ValueError(f"Expected a standalone local model: {model}")
        if not 0 < max_model_len <= 16_384:
            raise ValueError("LLM context must be at most 16,384 tokens")
        self.max_model_len, self.max_new_tokens = max_model_len, max_new_tokens
        self.seed, self.thinking = seed, thinking
        self.peak_context_tokens = 0
        self.llm = LLM(
            model=str(model), tokenizer=str(model), max_model_len=max_model_len,
            gpu_memory_utilization=float(os.environ.get("V75_GPU_MEMORY_UTILIZATION", "0.62")),
            tensor_parallel_size=1, seed=seed, max_num_seqs=1,
            enforce_eager=os.environ.get("V75_ENFORCE_EAGER") == "1",
        )
        self.tok = self.llm.get_tokenizer()
        self._sampling = {}

    @contextlib.contextmanager
    def sampling(self, **params):

        self._sampling = dict(params)
        try:
            yield
        finally:
            self._sampling = {}

    def _decode(self, ids, max_tokens, stop):
        from vllm import SamplingParams

        params = SamplingParams(**{"temperature": 0, "seed": self.seed, **self._sampling}, max_tokens=max_tokens,
                                skip_special_tokens=False, stop=stop,
                                include_stop_str_in_output=True)
        request = self.llm.generate([{"prompt_token_ids": ids}], params, use_tqdm=False)[0]
        if request.prompt_token_ids != ids:
            raise RuntimeError("vLLM changed the counted prompt token IDs")
        return request.outputs[0]

    def _generate(self, prompt, max_tokens, stop=None):
        ids = self.tok(prompt, add_special_tokens=False)["input_ids"]
        room = self.max_model_len - len(ids)
        if room <= 0:
            raise ValueError("Prompt exhausted the LLM context")
        out = self._decode(ids, min(max_tokens, room), stop)
        total = len(ids) + len(out.token_ids)
        if total > self.max_model_len:
            raise RuntimeError("LLM exceeded the configured context")
        self.peak_context_tokens = max(self.peak_context_tokens, total)
        return out

    def _one_stop(self, prompt, max_tokens, stop):
        out = self._generate(prompt, max_tokens, stop)
        return out.text, out.finish_reason

    def _one_stream_loop(self, prompt, max_tokens, n, k, w, stop=None, hist=None):
        out = self._generate(prompt, max_tokens, stop)
        prefix = list(hist or [])
        ids = prefix + list(out.token_ids)
        loop = repeated_ngram(ids, n, k, w, start=len(prefix))
        if loop and "</think>" not in self.tok.decode(ids[:loop["detected_at"]], skip_special_tokens=False):
            ids = ids[:loop["detected_at"]]
            text = self.tok.decode(ids[len(prefix):], skip_special_tokens=False)
            return {"text": text, "ids": ids, "loop": loop}
        return {"text": out.text, "ids": ids, "loop": None}

    def generate_capped_loop(self, prompts, max_tokens, n, k, w):
        return [self._one_stream_loop(prompt, max_tokens, n, k, w) for prompt in prompts]

    def generate_capped(self, prompts, max_tokens):
        return [self._generate(prompt, max_tokens).text for prompt in prompts]

    def generate(self, prompts, episodes=None):
        return self.generate_capped(prompts, self.max_new_tokens)
