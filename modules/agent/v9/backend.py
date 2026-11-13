import contextlib
from pathlib import Path

from modules.llm.vllm_local import (
    LOG,
    LOOP_CUT_STREAM,
    LoopDetector,
    early_abort_enabled,
    log_request,
    loop_cut,
    repeated_ngram as _repeated_ngram,
    stream_loop_segment,
    usage_of,
)

from .decoding import _ChatTemplate


def repeated_ngram(ids, n, k, window, start=0):
    """This backend's detection rule (`stream`: kth_start is the occurrence that completed the detection)."""
    return _repeated_ngram(ids, n, k, window, start, LOOP_CUT_STREAM)


class LocalBackend(_ChatTemplate):
    loop_rule = LOOP_CUT_STREAM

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
        self._sampling = {}
        self.peak_context_tokens = 0

    @contextlib.contextmanager
    def sampling(self, **params):

        self._sampling = dict(params)
        try:
            yield
        finally:
            self._sampling = {}

    def _params(self, prompt, max_tokens, stop):
        """SamplingParams of one request, and the prompt's token count."""
        from vllm import SamplingParams

        prompt_tokens = self.count_tokens(prompt)
        room = 16384 - prompt_tokens
        if room <= 0:
            raise ValueError("Prompt exhausted the 16,384-token context")
        params = SamplingParams(**{"temperature": 0, "seed": self.seed, **getattr(self, "_sampling", {})},
                                max_tokens=min(max_tokens, room), skip_special_tokens=False, stop=stop,
                                include_stop_str_in_output=True)
        return params, prompt_tokens

    def _account(self, request, prompt_tokens: int, generated: int, aborted: bool = False) -> None:
        prompt_ids = getattr(request, "prompt_token_ids", None)
        n_prompt = len(prompt_ids) if prompt_ids is not None else prompt_tokens
        log_request(usage_of(self), n_prompt, request, generated, aborted)
        self.peak_context_tokens = max(getattr(self, "peak_context_tokens", 0), n_prompt + generated)

    def _generate(self, prompt, max_tokens, stop=None):
        params, prompt_tokens = self._params(prompt, max_tokens, stop)
        request = self.llm.generate([prompt], params, use_tqdm=False)[0]
        out = request.outputs[0]
        self._account(request, prompt_tokens, len(out.token_ids))
        return out

    def _one_stop(self, prompt, max_tokens, stop):
        out = self._generate(prompt, max_tokens, stop)
        return out.text, out.finish_reason

    def _text(self, ids) -> str:
        return self.tok.decode(ids, skip_special_tokens=False)

    def _stream_segment(self, prompt, max_tokens, stop, history, n, k, w):
        """Early-abort path (same prompt string as `_generate`); None means: use the post-hoc path."""
        if getattr(self, "llm", None) is None or getattr(self, "_streaming_broken", False) or not early_abort_enabled():
            return None
        params, prompt_tokens = self._params(prompt, max_tokens, stop)
        try:
            seg = stream_loop_segment(self.llm, prompt, params, history, n, k, w, self._text, self.loop_rule)
        except Exception as exc:
            self._streaming_broken = True
            LOG.warning("early loop abort disabled, falling back to post-hoc cut: %r", exc)
            return None
        if seg is None:
            return None
        self._account(seg.request, prompt_tokens, len(seg.generated), seg.aborted)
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
