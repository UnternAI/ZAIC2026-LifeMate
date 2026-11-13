"""Optional local stock rerankers over grounded, bounded context candidates.

No extraction, generation, transcript access or fallback occurs here. Rendered
inputs and receipts are local diagnostics, not publishable context artifacts.
"""
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
import json
import math
from numbers import Real
import os
from pathlib import Path
import time


QWEN_REVISION = "e61197ed45024b0ed8a2d74b80b4d909f1255473"
BGE_REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
INSTRUCTION = ("Given the permitted conversation context, judge whether the candidate is "
               "relevant to the current focus expressed in that context.")
RENDERER_VERSION = "context-candidate-provenance-v1"
QWEN_PREFIX = ('<|im_start|>system\nJudge whether the Document meets the requirements based on the Query '
               'and the Instruct provided. Note that the answer can only be "yes" or "no".'
               '<|im_end|>\n<|im_start|>user\n')
QWEN_SUFFIX = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def _hash(value):
    return sha256(value.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class RankerPair:
    query: str
    document: str
    candidate_key: str


@dataclass(frozen=True)
class RankerScores:
    scores: tuple[float, ...]
    audit: dict


def render_pairs(pool):

    from .model_hotwords import CandidatePool
    if not isinstance(pool, CandidatePool):
        raise TypeError("Expected CandidatePool")
    query = _json([dict(source=c.source, turn=c.turn, field=c.field, start=c.start, text=c.text)
                   for c in pool.inputs])
    occurrences = {}
    for c in pool.candidates:
        if c.reason != "eligible":
            continue
        if type(c.chunk) is not int or not 0 <= c.chunk < len(pool.inputs):
            raise ValueError("Candidate has invalid context chunk")
        chunk = pool.inputs[c.chunk]
        begin, end = c.start - chunk.start, c.end - chunk.start
        if (not 0 <= begin < end <= len(chunk.text) or chunk.text[begin:end] != c.text or
                chunk.model_text[c.prompt_start:c.prompt_end] != c.text or
                (c.source, c.turn, c.field) != (chunk.source, chunk.turn, chunk.field)):
            raise ValueError("Ranker candidate is not its literal context span")
        occurrences.setdefault(c.text.upper(), []).append(dict(
            literal=c.text, source=c.source, turn=c.turn, field=c.field,
            start=c.start, end=c.end, chunk_start=chunk.start, snippet=chunk.text))
    pairs = []
    seen = set()
    for c in pool.ranked:
        key = c.text.upper()
        if c not in pool.candidates or c.reason != "eligible" or key not in occurrences or key in seen:
            raise ValueError("Candidate pool contains invalid or duplicate rankable candidate")
        seen.add(key)
        pairs.append(RankerPair(query, _json(dict(candidate=c.text, occurrences=occurrences[key])), key))
    if seen != set(occurrences):
        raise ValueError("Candidate pool omits eligible candidates before ranking")
    return tuple(pairs)


def validate_scores(scores, count):
    try:
        values = tuple(scores)
    except TypeError as exc:
        raise ValueError("Ranker scores must be a numeric sequence") from exc
    if len(values) != count:
        raise ValueError(f"Ranker returned {len(values)} scores for {count} candidates")
    if any(isinstance(s, bool) or not isinstance(s, Real) or not math.isfinite(s) for s in values):
        raise ValueError("Ranker scores must be finite numeric values")
    return tuple(float(s) for s in values)


def _local_assets(value):
    path = Path(value).resolve()
    def safe(p):
        if any(part.casefold().endswith("_environment") for part in p.parts):
            raise ValueError("Environment paths are forbidden")
    safe(path)
    if not path.is_dir():
        raise FileNotFoundError(path)
    files = []
    for root, dirs, names in os.walk(path, followlinks=False):
        for name in dirs:
            child = Path(root) / name
            safe(child)
            safe(child.resolve())
            if child.is_symlink():
                raise ValueError("Model asset directories may not contain directory symlinks")
        for name in names:
            child = Path(root) / name
            safe(child.resolve())
            if child.is_file():
                files.append(child)
    for name in ("config.json", "tokenizer_config.json"):
        if not (path / name).is_file():
            raise FileNotFoundError(path / name)
    if not (path / "tokenizer.json").is_file():
        raise FileNotFoundError(path / "tokenizer.json")
    if not any(p.name.endswith(".safetensors") for p in files):
        raise FileNotFoundError(f"No local safetensors weights in {path}")
    return path, tuple(sorted(files))


class _StockContextRanker:
    def __init__(self, model_dir, *, revision=None, device="cuda", dtype="bfloat16",
                 max_pair_tokens=2048, batch_size=8, seed=0, max_score_seconds=None):
        revision = revision or self.revision
        if revision != self.revision:
            raise ValueError("Only the approved pinned ranker revision is supported")
        for name, value in (("max_pair_tokens", max_pair_tokens), ("batch_size", batch_size)):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if max_pair_tokens > 16384:
            raise ValueError("max_pair_tokens exceeds the 16384-token runtime ceiling")
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("seed must be a uint32 integer")
        if dtype not in {"float32", "float16", "bfloat16"}:
            raise ValueError("Unsupported ranker dtype")
        if max_score_seconds is not None and (type(max_score_seconds) not in (int, float) or
                not math.isfinite(max_score_seconds) or max_score_seconds <= 0):
            raise ValueError("max_score_seconds must be a positive finite number")
        self.model_dir, self.asset_paths = _local_assets(model_dir)
        self.device, self.dtype = device, dtype
        self.max_pair_tokens, self.batch_size, self.seed = max_pair_tokens, batch_size, seed
        self.max_score_seconds = max_score_seconds

        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import torch
        from transformers import AutoTokenizer, AutoConfig, AutoModelForCausalLM, AutoModelForSequenceClassification
        self._torch = torch
        self._seed()
        config = AutoConfig.from_pretrained(str(self.model_dir), local_files_only=True, trust_remote_code=False)
        maximum = getattr(config, "max_position_embeddings", None)
        if type(maximum) is not int or maximum <= 0:
            raise ValueError("Ranker config does not declare a usable token maximum")

        self.model_max_tokens = maximum - 2 if self.backend == "bge" else maximum
        if max_pair_tokens > min(16384, self.model_max_tokens):
            raise ValueError(f"max_pair_tokens exceeds model maximum {self.model_max_tokens}")
        self._tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True,
            trust_remote_code=False, padding_side="left" if self.backend == "qwen" else "right")
        loader = AutoModelForCausalLM if self.backend == "qwen" else AutoModelForSequenceClassification
        started = time.perf_counter()
        self._model = loader.from_pretrained(str(self.model_dir), local_files_only=True,
            trust_remote_code=False, torch_dtype=getattr(torch, dtype), attn_implementation="sdpa").to(device).eval()
        self._sync()
        self.load_seconds = time.perf_counter() - started
        self.parameter_count = sum(p.numel() for p in self._model.parameters())
        if self.backend == "qwen":
            self._prefix = self._tokenizer.encode(QWEN_PREFIX, add_special_tokens=False)
            self._suffix = self._tokenizer.encode(QWEN_SUFFIX, add_special_tokens=False)
            self._no = self._tokenizer.convert_tokens_to_ids("no")
            self._yes = self._tokenizer.convert_tokens_to_ids("yes")
            if (type(self._no) is not int or type(self._yes) is not int or self._no == self._yes or
                    self._no == self._tokenizer.unk_token_id or self._yes == self._tokenizer.unk_token_id):
                raise ValueError("Qwen tokenizer lacks distinct stock yes/no tokens")

    def _seed(self):
        torch = self._torch
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)

    def _sync(self):
        if str(self.device).startswith("cuda"):
            self._torch.cuda.synchronize(self.device)

    def score(self, pairs):
        pairs = tuple(pairs)
        if any(not isinstance(p, RankerPair) or not all(isinstance(v, str) for v in
                   (p.query, p.document, p.candidate_key)) for p in pairs):
            raise TypeError("Expected rendered RankerPair values")
        self._seed()
        self._model.eval()
        self._sync()
        started = time.perf_counter()
        def check_time():
            if self.max_score_seconds is not None and time.perf_counter() - started > self.max_score_seconds:
                raise TimeoutError("Ranker score time budget exceeded (checked between batches; no fallback)")
        encoded, token_counts, input_hashes = [], [], []
        for p in pairs:
            if self.backend == "qwen":
                body = f"<Instruct>: {INSTRUCTION}\n<Query>: {p.query}\n<Document>: {p.document}"
                tokens = self._prefix + self._tokenizer.encode(body, add_special_tokens=False) + self._suffix
                row = dict(input_ids=tokens, attention_mask=[1] * len(tokens))
            else:
                row = dict(self._tokenizer(p.query, p.document, truncation=False, padding=False))
                tokens = row["input_ids"]
            count = len(tokens)
            if count > self.max_pair_tokens:
                raise ValueError(f"Ranker token budget exceeded for {p.candidate_key!r}: {count} > {self.max_pair_tokens}; no truncation")
            encoded.append(row)
            token_counts.append(count)
            input_hashes.append(_hash(_json(row)))
            check_time()
        tokenize_seconds = time.perf_counter() - started
        scores = []
        score_started = time.perf_counter()
        with self._torch.inference_mode():
            for offset in range(0, len(encoded), self.batch_size):
                check_time()
                batch = self._tokenizer.pad(encoded[offset:offset+self.batch_size], padding=True, return_tensors="pt")
                batch = {key: value.to(self.device) for key, value in batch.items()}
                if self.backend == "qwen":
                    logits = self._model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1, :]
                    values = self._torch.stack([logits[:, self._no], logits[:, self._yes]], dim=1).float()
                    values = values.log_softmax(dim=1)[:, 1].exp()
                else:
                    values = self._model(**batch, return_dict=True).logits
                    if values.ndim != 2 or values.shape[1] != 1:
                        raise ValueError("BGE must return one raw logit per candidate")
                    values = values.view(-1).float()
                scores.extend(values.cpu().tolist())
                self._sync()
                check_time()
        self._sync()
        finished = time.perf_counter()
        return RankerScores(validate_scores(scores, len(pairs)), dict(
            renderer_version=RENDERER_VERSION, rendered_input_hashes=[_hash(_json(dict(
                query=p.query, document=p.document, candidate_key=p.candidate_key))) for p in pairs],
            model_input_hashes=input_hashes, token_counts=token_counts, total_tokens=sum(token_counts),
            max_tokens=max(token_counts, default=0), truncated=False, candidates_scored=len(pairs),
            tokenize_seconds=tokenize_seconds, score_seconds=finished-score_started,
            total_seconds=finished-started))

    def settings(self):
        return dict(backend=self.backend, model=self.model_name, declared_source_revision=self.revision,
            model_dir=str(self.model_dir), local_files_only=True, device=str(self.device), dtype=self.dtype,
            max_pair_tokens=self.max_pair_tokens, model_max_tokens=self.model_max_tokens,
            batch_size=self.batch_size, seed=self.seed, deterministic_algorithms=True,
            max_score_seconds=self.max_score_seconds, time_budget_policy="check_between_batches_no_preemption",
            renderer_version=RENDERER_VERSION, instruction=INSTRUCTION if self.backend == "qwen" else None,
            scoring="stock_yes_no_probability" if self.backend == "qwen" else "raw_sequence_classification_logit",
            transformers_version=version("transformers"), torch_version=version("torch"))

    def model_receipts(self):
        from .model_hotwords import _receipts
        return dict(**self.settings(), parameter_count=self.parameter_count, load_seconds=self.load_seconds,
            files=_receipts(self.asset_paths), scope="local bytes; declared source revision requires external provenance receipt")


class QwenContextRanker(_StockContextRanker):
    backend = "qwen"
    model_name = "Qwen/Qwen3-Reranker-0.6B"
    revision = QWEN_REVISION


class BGEContextRanker(_StockContextRanker):
    backend = "bge"
    model_name = "BAAI/bge-reranker-v2-m3"
    revision = BGE_REVISION
