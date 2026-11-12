"""Optional stock NER selectors over bounded, inference-visible context only.

No audio or transcript enters this module. Audit records contain raw context and
must stay in local diagnostics. Importing this module loads no optional model.
"""
from dataclasses import asdict, dataclass
from importlib.metadata import version
from itertools import islice
import json
import math
from pathlib import Path
import re
import unicodedata


GLINER_REVISION = "443d26d654e0324125a96bebd8e796c14ff2efe6"
GLINER_LABELS = ("person", "organization", "location", "product", "event", "device", "song", "playlist")


@dataclass(frozen=True)
class InputLimits:
    max_nodes: int = 2048
    max_depth: int = 8
    max_strings: int = 128
    max_string_chars: int = 2048
    chunk_chars: int = 384
    max_input_chars: int = 8192
    max_model_chars: int = 16384
    max_chunks: int = 128
    max_candidates: int = 256
    max_phrase_chars: int = 96

    def __post_init__(self):
        if any(type(v) is not int or v <= 0 for v in asdict(self).values()):
            raise ValueError("Selector limits must be positive integers")


@dataclass(frozen=True)
class ContextChunk:
    text: str
    source: str
    turn: int
    field: str
    start: int
    prefix: str

    @property
    def model_text(self):
        return self.prefix + self.text


@dataclass(frozen=True)
class EntitySpan:
    start: int
    end: int
    label: str
    score: float | None = None


@dataclass(frozen=True)
class Candidate:
    text: str
    source: str
    turn: int
    field: str
    start: int
    end: int
    label: str
    score: float | None
    chunk: int
    prompt_start: int
    prompt_end: int
    reason: str = "eligible"


@dataclass(frozen=True)
class ModelSelection:
    selected: tuple[Candidate, ...]
    backup_selected: tuple[Candidate, ...]
    candidates: tuple[Candidate, ...]
    inputs: tuple[ContextChunk, ...]
    counts: dict
    ranking: dict | None = None

    @property
    def words(self):
        return [c.text.upper() for c in self.selected]

    @property
    def backup_words(self):
        return [c.text.upper() for c in self.backup_selected]

    def audit(self):
        """Raw phrases and source offsets: never publish these records."""
        main, backup = set(self.selected), set(self.backup_selected)
        rows = [dict(asdict(c), selected=c in main, backup_selected=c in backup,
                     main_disposition="selected" if c in main else c.reason if c.reason != "eligible" else "duplicate_or_budget",
                     backup_disposition="selected" if c in backup else c.reason if c.reason != "eligible" else "duplicate_or_budget")
                for c in self.candidates]
        if self.ranking is not None:
            scores = self.ranking["scores_by_key"]
            for row, candidate in zip(rows, self.candidates):
                row["ranker_score"] = scores.get(candidate.text.upper()) if candidate.reason == "eligible" else None
                if candidate.reason == "eligible" and candidate.text.upper() in self.ranking["below_threshold"]:
                    row["main_disposition"] = row["backup_disposition"] = "ranker_threshold"
        return rows


@dataclass(frozen=True)
class CandidatePool:
    """Extraction result reused unchanged across same-pool ranking branches."""
    candidates: tuple[Candidate, ...]
    inputs: tuple[ContextChunk, ...]
    counts: dict
    ranked: tuple[Candidate, ...]


def _id_field(key):

    key = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", key).casefold()
    key = re.sub(r"[^a-z0-9]+", "_", key).strip("_")
    return key in {"id", "ids", "uuid", "guid"} or key.endswith(("_id", "_ids", "_uuid", "_guid"))


def context_chunks(item, *, mode="history+profile", limits=None):
    """Return literal chunks plus provenance, with bounded traversal work.

    Order is assistant turn order, text, result fields, argument fields, profile.
    Mapping insertion order is retained. Overlong strings are skipped whole;
    chunking only splits permitted strings and preserves source offsets.
    """
    if mode not in {"none", "history", "history+profile"}:
        raise ValueError("Unsupported hotword mode")
    limits = limits or InputLimits()
    counts = dict(nodes=0, strings=0, characters=0, model_characters=0, skipped_depth=0,
                  skipped_long_strings=0, skipped_ids=0, input_budget_exhausted=False)
    chunks = []
    stopped = False

    def enter(depth):
        nonlocal stopped
        if stopped:
            return False
        if counts["nodes"] >= limits.max_nodes:
            counts["input_budget_exhausted"] = stopped = True
            return False
        counts["nodes"] += 1
        if depth > limits.max_depth:
            counts["skipped_depth"] += 1
            return False
        return True

    def walk(value, source, turn, field, depth=0):
        nonlocal stopped
        if not enter(depth):
            return
        if isinstance(value, str):
            if len(value) > limits.max_string_chars:
                counts["skipped_long_strings"] += 1
                return
            if not value:
                return
            if (counts["strings"] >= limits.max_strings or
                    counts["characters"] + len(value) > limits.max_input_chars):
                counts["input_budget_exhausted"] = stopped = True
                return
            counts["strings"] += 1
            counts["characters"] += len(value)
            start = 0
            while start < len(value):
                if len(chunks) >= limits.max_chunks:
                    counts["input_budget_exhausted"] = stopped = True
                    return
                end = min(start + limits.chunk_chars, len(value))

                if end < len(value):
                    boundary = value.rfind(" ", start + 1, end + 1)
                    if boundary > start:
                        end = boundary
                prefix = json.dumps(dict(source=source, turn=turn, field=field[:256]),
                                    ensure_ascii=False, separators=(",", ":")) + "\nvalue: "
                model_chars = len(prefix) + end - start
                if counts["model_characters"] + model_chars > limits.max_model_chars:
                    counts["input_budget_exhausted"] = stopped = True
                    return
                chunks.append(ContextChunk(value[start:end], source, turn, field, start, prefix))
                counts["model_characters"] += model_chars
                start = end
        elif isinstance(value, dict):
            for key, child in value.items():
                if not enter(depth + 1):
                    if stopped:
                        break
                    continue
                if not isinstance(key, str) or len(key) > 128:
                    continue
                if _id_field(key):
                    counts["skipped_ids"] += 1
                    continue
                walk(child, source, turn, f"{field}.{key}", depth + 1)
        elif isinstance(value, list):
            for i, child in enumerate(value):
                if stopped:
                    break
                walk(child, source, turn, f"{field}[{i}]", depth + 1)

    if mode == "none":
        return (), counts
    history = item.get("history")
    if isinstance(history, list):
        for turn, row in enumerate(history):
            if not enter(0):
                break
            if not isinstance(row, dict) or row.get("role") != "assistant":
                continue
            if isinstance(row.get("text"), str):
                walk(row["text"], "assistant_text", turn, "text")
            walk(row.get("tool_results"), "tool_result", turn, "tool_results")
            calls = row.get("tool_calls")
            if isinstance(calls, list):
                for i, call in enumerate(calls):
                    if not enter(0):
                        break
                    if isinstance(call, dict):
                        walk(call.get("arguments"), "tool_argument", turn, f"tool_calls[{i}].arguments")
    context = item.get("context")
    if mode == "history+profile" and isinstance(context, dict):
        walk(context.get("user_profile"), "profile", -1, "user_profile")
    return tuple(chunks), counts


def _protocol_valid(text):
    return (bool(text.strip()) and text == text.strip() and
            not any(c in "/:\\\u2028\u2029" or unicodedata.category(c) == "Cc" for c in text))


class ModelHotwordSelector:

    def __init__(self, extractor, *, limits=None, ranker=None, threshold=None):
        if not callable(getattr(extractor, "extract", None)) or type(getattr(extractor, "ranked", None)) is not bool:
            raise TypeError("Extractor must implement extract() and boolean ranked")
        self.extractor = extractor
        self.limits = limits or InputLimits()
        if ranker is not None and not callable(getattr(ranker, "score", None)):
            raise TypeError("Ranker must implement score(pairs)")
        if threshold is not None and (type(threshold) not in (int, float) or not math.isfinite(threshold)):
            raise ValueError("Ranker threshold must be finite")
        if threshold is not None and ranker is None:
            raise ValueError("Ranker threshold requires a ranker")
        self.ranker, self.threshold = ranker, threshold

    def select(self, item, *, mode="history+profile", max_n=20):
        if type(max_n) is not int or max_n <= 0:
            raise ValueError("max_n must be a positive integer")
        return self.select_pool(self.extract_pool(item, mode=mode), max_n=max_n)

    def extract_pool(self, item, *, mode="history+profile"):
        """Extract once without applying either decoder's top-K budget."""
        inputs, counts = context_chunks(item, mode=mode, limits=self.limits)
        records = []
        counts["candidate_budget_exhausted"] = False
        counts["rejected_outside_value"] = 0
        observed = 0
        for chunk_index, chunk in enumerate(inputs):
            remaining = self.limits.max_candidates - observed
            if remaining <= 0:
                counts["candidate_budget_exhausted"] = True
                break
            spans = self.extractor.extract(chunk.model_text)
            for span in islice(spans, remaining + 1):
                if observed >= self.limits.max_candidates:
                    counts["candidate_budget_exhausted"] = True
                    break
                if (not isinstance(span, EntitySpan) or type(span.start) is not int or
                        type(span.end) is not int or not 0 <= span.start < span.end <= len(chunk.model_text) or
                        not isinstance(span.label, str)):
                    raise ValueError("Malformed or ungrounded extractor span")
                observed += 1
                if self.extractor.ranked and (not isinstance(span.score, (int, float)) or
                        isinstance(span.score, bool) or not math.isfinite(span.score) or not 0 <= span.score <= 1):
                    raise ValueError("Ranked extractor must return finite confidence in [0, 1]")
                prefix_chars = len(chunk.prefix)
                if span.start < prefix_chars:
                    counts["rejected_outside_value"] += 1
                    continue
                value_start, value_end = span.start - prefix_chars, span.end - prefix_chars
                text = chunk.text[value_start:value_end]
                reason = "eligible"
                if len(text) > self.limits.max_phrase_chars or len(text.upper()) > self.limits.max_phrase_chars:
                    reason = "phrase_length"
                elif not _protocol_valid(text) or not _protocol_valid(text.upper()):
                    reason = "protocol"
                records.append(Candidate(text, chunk.source, chunk.turn, chunk.field,
                    chunk.start + value_start, chunk.start + value_end, span.label,
                    float(span.score) if span.score is not None else None, chunk_index,
                    span.start, span.end, reason))
        eligible = [c for c in records if c.reason == "eligible"]
        if self.extractor.ranked:
            eligible.sort(key=lambda c: (-c.score, c.chunk, c.start, c.end))
        else:
            eligible.sort(key=lambda c: (c.chunk, c.start, c.end))
        unique = {}
        for candidate in eligible:
            unique.setdefault(candidate.text.upper(), candidate)
        ranked = tuple(unique.values())
        counts.update(observed_model_spans=observed, candidate_count=len(records), unique_candidates=len(ranked))
        return CandidatePool(tuple(records), inputs, counts, ranked)

    def select_pool(self, pool, *, max_n=20):
        """Select from a fixed extractor pool; ranker never receives the item."""
        if type(max_n) is not int or max_n <= 0:
            raise ValueError("max_n must be a positive integer")
        if not isinstance(pool, CandidatePool):
            raise TypeError("Expected CandidatePool")
        ranked, counts, ranking = pool.ranked, dict(pool.counts), None
        if self.ranker is not None:
            from .context_ranker import render_pairs, validate_scores
            pairs = render_pairs(pool)
            result = self.ranker.score(pairs)
            scores = validate_scores(result.scores, len(ranked))
            keyed = dict(zip((c.text.upper() for c in ranked), scores))
            below = [key for key, score in keyed.items() if self.threshold is not None and score < self.threshold]

            full_order = tuple(c for _, c in sorted(enumerate(ranked), key=lambda row: (-scores[row[0]], row[0])))
            ranked = tuple(c for c in full_order if c.text.upper() not in below)
            ranking = dict(result.audit, settings=self.ranker.settings(), threshold=self.threshold,
                           scores_by_key=keyed, below_threshold=below,
                           pool_keys=[c.text.upper() for c in pool.ranked],
                           full_order=[c.text.upper() for c in full_order],
                           filtered_order=[c.text.upper() for c in ranked])
            counts["ranker_scored_candidates"] = len(scores)
            counts["ranker_filtered_candidates"] = len(below)
        counts.update(
                      main_over_budget=max(0, len(ranked) - max_n),
                      backup_over_budget=max(0, len(ranked) - 20))
        return ModelSelection(ranked[:max_n], ranked[:20], pool.candidates, pool.inputs, counts, ranking)

    def settings(self):
        settings = dict(policy="model", extractor=self.extractor.settings(), limits=asdict(self.limits),
                    ranking="model_confidence_stable_ties" if self.extractor.ranked else "source_span_order",
                    backup_budget=20, source_scope="assistant_history_and_user_profile_only")
        if self.ranker is not None:
            settings.update(ranking="context_ranker_stable_ties", ranker=self.ranker.settings(), threshold=self.threshold)
        return settings

    def model_receipts(self):
        if self.ranker is None:
            return self.extractor.model_receipts()
        return dict(extractor=self.extractor.model_receipts(), ranker=self.ranker.model_receipts())


def _receipts(paths):
    from .weights import sha256
    return [dict(file=str(p), bytes=p.stat().st_size, sha256=sha256(p)) for p in paths]


def configured_hotword_selector(selector=None, *, method="underthesea"):
    """Resolve the user's selected runtime method; load resources only on call."""
    if method not in {"underthesea", "legacy"}:
        raise ValueError("hotword_method must be underthesea or legacy")
    if method == "legacy":
        if selector is not None:
            raise ValueError("Legacy hotwords cannot use an injected model selector")
        return None
    return selector if selector is not None else ModelHotwordSelector(UndertheseaExtractor())


class UndertheseaExtractor:
    """Stock local Underthesea 8.3.0 CRF; confidence is unavailable."""
    ranked = False

    def __init__(self):
        from .ner_context import UndertheseaCRF
        self._backend = UndertheseaCRF()

    def extract(self, text):
        cursor, current = 0, None
        for row in self._backend(text):
            if (not isinstance(row, (list, tuple)) or len(row) != 4 or
                    not all(isinstance(v, str) for v in row)):
                raise ValueError("Malformed Underthesea CRF row")
            token, _, _, tag = row
            if tag != "O" and not (tag.startswith(("B-", "I-")) and len(tag) > 2):
                raise ValueError("Malformed Underthesea BIO tag")

            start = text.find(token, cursor) if token else -1
            if start < 0:
                if current is not None:
                    yield current
                current = None
                continue
            end, cursor = start + len(token), start + len(token)
            kind = tag[2:] if tag != "O" else None
            if (current is not None and tag.startswith("I-") and current.label == kind and
                    text[current.end:start].isspace()):
                current = EntitySpan(current.start, end, kind)
            else:
                if current is not None:
                    yield current
                current = EntitySpan(start, end, kind) if kind is not None else None
        if current is not None:
            yield current

    def settings(self):
        return dict(backend="underthesea", version=version("underthesea"), model="stock_crf", deep=False,
                    confidence_available=False, local_files_only=True)

    def model_receipts(self):
        return dict(**self.settings(), files=_receipts(self._backend.asset_paths))


class GLiNERExtractor:
    """Pinned multi-v2.1 loaded only from explicit local resources."""
    ranked = True

    def __init__(self, model_dir, *, encoder_dir, revision=GLINER_REVISION,
                 device="cpu", threshold=0.5, labels=GLINER_LABELS):
        if revision != GLINER_REVISION:
            raise ValueError("Only the approved GLiNER multi-v2.1 revision is supported")
        if not isinstance(threshold, (float, int)) or isinstance(threshold, bool) or not 0 <= threshold <= 1:
            raise ValueError("threshold must be in [0, 1]")
        if not labels or not all(isinstance(label, str) and label for label in labels):
            raise ValueError("labels must be nonempty strings")
        self.model_dir = _local_directory(model_dir)
        self.encoder_dir = _local_directory(encoder_dir)
        for name in ("gliner_config.json", "model.safetensors"):
            if not (self.model_dir / name).is_file():
                raise FileNotFoundError(self.model_dir / name)
        self.revision, self.device = revision, device
        self.threshold, self.labels = float(threshold), tuple(labels)

        from gliner import GLiNER
        from gliner.config import GLiNERConfig
        from safetensors.torch import load_file
        from transformers import AutoConfig, AutoTokenizer
        if version("gliner") != "0.2.21":
            raise RuntimeError("Model selector requires gliner 0.2.21")
        config = GLiNERConfig(**json.loads((self.model_dir / "gliner_config.json").read_text(encoding="utf-8")))
        config.model_name = str(self.encoder_dir)
        config.encoder_config = AutoConfig.from_pretrained(str(self.encoder_dir), local_files_only=True)
        tokenizer = AutoTokenizer.from_pretrained(str(self.encoder_dir), local_files_only=True)


        self._model = GLiNER(config, tokenizer=tokenizer, encoder_from_pretrained=False)
        self._model.resize_token_embeddings(add_tokens=["[FLERT]", config.ent_token, config.sep_token])
        self._model.model.load_state_dict(load_file(str(self.model_dir / "model.safetensors"), device="cpu"), strict=True)
        self._model = self._model.to(device).eval()

    def extract(self, text):
        import torch
        with torch.inference_mode():
            entities = self._model.predict_entities(text, list(self.labels), threshold=self.threshold)
        for entity in entities:
            start, end = entity["start"], entity["end"]
            if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text):
                raise ValueError("GLiNER returned an invalid source span")
            if entity.get("text") != text[start:end]:
                raise ValueError("GLiNER text is not its literal source span")
            yield EntitySpan(start, end, entity["label"], entity["score"])

    def settings(self):
        return dict(backend="gliner", version=version("gliner"), model="urchade/gliner_multi-v2.1",
            declared_source_revision=self.revision, model_dir=str(self.model_dir),
            encoder_dir=str(self.encoder_dir), device=self.device, threshold=self.threshold,
            labels=list(self.labels), local_files_only=True)

    def model_receipts(self):
        files = [self.model_dir / n for n in ("gliner_config.json", "model.safetensors")]
        files.extend(p for p in sorted(self.encoder_dir.iterdir()) if p.is_file())
        return dict(**self.settings(), files=_receipts(files), scope="local bytes; source provenance checked separately")


def _local_directory(value):
    path = Path(value).resolve()
    if any(part.casefold().endswith("_environment") for part in path.parts):
        raise ValueError("Environment paths are forbidden")
    if not path.is_dir():
        raise FileNotFoundError(path)
    return path
