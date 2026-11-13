from pathlib import Path

from modules.llm.vllm_local import (
    LOG,
    LOOP_CUT_STREAM,
    LoopDetector,
    early_abort_enabled,
    enable_debug_log,
    log_request,
    loop_cut,
    repeated_ngram,
    stream_loop_segment,
)

from .decoding import _ChatTemplate


class LocalBackend(_ChatTemplate):
    loop_rule = LOOP_CUT_STREAM

    def __init__(self, model, seed=0, gpu_memory_utilization=0.72):
        from vllm import LLM

        model = Path(model).resolve()
        if not (model / "config.json").is_file() or (model / "adapter_config.json").exists():
            raise ValueError(f"Expected a standalone merged model: {model}")
        enable_debug_log()
        self.cache_stats = {}
        self.llm = LLM(model=str(model), tokenizer=str(model), max_model_len=16384,
                       gpu_memory_utilization=gpu_memory_utilization,
                       tensor_parallel_size=1, seed=seed, max_num_seqs=1)
        self.tok = self.llm.get_tokenizer()
        self.thinking, self.workers, self.seed = True, 1, seed
        self.body = {"max_tokens": 1536}

    def _params(self, prompt, max_tokens, stop):
        from vllm import SamplingParams

        room = 16384 - self.count_tokens(prompt)
        if room <= 0:
            raise ValueError("Prompt exhausted the 16,384-token context")
        return SamplingParams(temperature=0, seed=self.seed, max_tokens=min(max_tokens, room),
                              skip_special_tokens=False, stop=stop,
                              include_stop_str_in_output=True)

    def _stats(self) -> dict:
        if getattr(self, "cache_stats", None) is None:
            self.cache_stats = {}
        return self.cache_stats

    def _generate(self, prompt, max_tokens, stop=None):
        request = self.llm.generate([prompt], self._params(prompt, max_tokens, stop), use_tqdm=False)[0]
        prompt_ids = getattr(request, "prompt_token_ids", None)
        log_request(self._stats(), len(prompt_ids) if prompt_ids is not None else None, request,
                    len(request.outputs[0].token_ids))
        return request.outputs[0]

    def _one_stop(self, prompt, max_tokens, stop):
        out = self._generate(prompt, max_tokens, stop)
        return out.text, out.finish_reason

    def _text(self, ids) -> str:
        return self.tok.decode(ids, skip_special_tokens=False)

    def _stream_segment(self, prompt, max_tokens, stop, history, n, k, w):

        if getattr(self, "llm", None) is None or getattr(self, "_streaming_broken", False) or not early_abort_enabled():
            return None
        params = self._params(prompt, max_tokens, stop)
        try:
            seg = stream_loop_segment(self.llm, prompt, params, history, n, k, w, self._text, self.loop_rule)
        except Exception as exc:
            self._streaming_broken = True
            LOG.warning("early loop abort disabled, falling back to post-hoc cut: %r", exc)
            return None
        if seg is None:
            return None
        prompt_ids = seg.prompt_token_ids
        log_request(self._stats(), len(prompt_ids) if prompt_ids is not None else None, seg.request,
                    len(seg.generated), seg.aborted)
        return seg.result

    def _one_stream_loop(self, prompt, max_tokens, n, k, w, stop=None, hist=None):
        history = list(hist or [])
        result = self._stream_segment(prompt, max_tokens, stop, history, n, k, w)
        if result is not None:
            return result
        out = self._generate(prompt, max_tokens, stop)
        generated = list(out.token_ids)
        loop = LoopDetector(n, k, w, history, self.loop_rule).feed(generated)
        return loop_cut(history, generated, out.text, loop, self._text, self.loop_rule)

    def generate_capped(self, prompts, max_tokens):
        return [self._generate(p, max_tokens).text for p in prompts]

    def generate(self, prompts, episodes=None):
        return self.generate_capped(prompts, self.body["max_tokens"])
