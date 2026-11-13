"""Gip v3: three deterministic CPU decoders, contextual biasing and length guards."""
from dataclasses import asdict, dataclass
from pathlib import Path

from .audio import SAMPLE_RATE, safe_path
from .hotwords import build_hotwords, format_hotwords
from .textnorm import norm
from .variants import normalize_variants


@dataclass(frozen=True)
class GipConfig:
    threads: int = 8
    batch_size: int = 24
    beam: int = 12
    score: float = 2.5
    backup_beam: int = 4
    backup_score: float = 2.5
    blank_penalty: float = 0.0
    max_hotwords: int = 20
    min_syllables: int = 2
    hotword_mode: str = "history+profile"
    hotword_policy: str = "legacy"
    guard_theta: float = 0.85

    def __post_init__(self):
        if min(self.threads, self.batch_size, self.beam, self.backup_beam, self.max_hotwords, self.min_syllables) <= 0:
            raise ValueError("Gip sizes and thread counts must be positive")
        if not 0 < self.guard_theta <= 1:
            raise ValueError("guard_theta must be in (0, 1]")
        if self.hotword_mode not in {"none", "history", "history+profile"}:
            raise ValueError("Unsupported hotword mode")
        if self.hotword_policy not in {"legacy", "context_v1", "model"}:
            raise ValueError("Unsupported hotword policy")


def fallback(main, backup, theta):
    return backup if len(norm(main)) < theta * len(norm(backup)) else main


class GipDecoder:
    required_files = ("encoder.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt", "bpe.vocab")

    def __init__(self, model_dir, config=None, *, rule_safety=False, hotword_selector=None):
        if type(rule_safety) is not bool:
            raise ValueError("rule_safety must be a bool")
        self.rule_safety = rule_safety
        self.config = config or GipConfig()
        self.hotword_selector = hotword_selector
        if self.config.hotword_policy == "model" and hotword_selector is None:
            raise ValueError("Model hotword policy requires an explicit local selector")
        if hotword_selector is not None and self.config.hotword_policy != "model":
            raise ValueError("Model selector requires model hotword policy")
        self.model_dir = Path(model_dir).resolve()
        for name in self.required_files:
            if not safe_path(self.model_dir, name).is_file():
                raise FileNotFoundError(self.model_dir / name)
        import sherpa_onnx

        c = self.config

        def create(hotwords, beam, score, penalty):
            args = dict(num_threads=c.threads, sample_rate=SAMPLE_RATE, feature_dim=80,
                        decoding_method="modified_beam_search", max_active_paths=beam, blank_penalty=penalty)
            if hotwords:
                args.update(modeling_unit="bpe", bpe_vocab=str(self.model_dir / "bpe.vocab"), hotwords_score=score)
            return sherpa_onnx.OfflineRecognizer.from_transducer(
                encoder=str(self.model_dir / "encoder.onnx"), decoder=str(self.model_dir / "decoder.onnx"),
                joiner=str(self.model_dir / "joiner.onnx"), tokens=str(self.model_dir / "tokens.txt"), **args)

        self.plain = create(False, c.backup_beam, 0, 0.0)
        self.hot4 = create(True, c.backup_beam, c.backup_score, 0.0)
        self.main = create(True, c.beam, c.score, c.blank_penalty)

    def _decode(self, recognizer, waves, hotwords=None):
        result = []
        for start in range(0, len(waves), self.config.batch_size):
            streams = []
            for wave in waves[start:start + self.config.batch_size]:
                stream = recognizer.create_stream(hotwords=hotwords) if hotwords else recognizer.create_stream()
                stream.accept_waveform(SAMPLE_RATE, wave)
                streams.append(stream)
            recognizer.decode_streams(streams)
            result.extend(s.result.text if self.rule_safety else s.result.text.strip().lower() for s in streams)
        return result

    def transcribe(self, waves, item, *, selection=None):
        c = self.config
        if c.hotword_policy == "model":
            if selection is None:
                selection = self.hotword_selector.select(item, mode=c.hotword_mode, max_n=c.max_hotwords)
            from .model_hotwords import ModelSelection
            if not isinstance(selection, ModelSelection):
                raise TypeError("Model hotword policy requires ModelSelection")
            hotwords = format_hotwords(selection.words)
            backup = format_hotwords(selection.backup_words)
        elif c.hotword_policy == "context_v1":
            from .contextual import select_hotwords
            selection = selection or select_hotwords(item, mode=c.hotword_mode, max_n=c.max_hotwords)
            hotwords = format_hotwords(selection.words)
            backup = hotwords
        else:
            hotwords = format_hotwords(build_hotwords(item, mode=c.hotword_mode, max_n=c.max_hotwords, min_syl=c.min_syllables))
            backup = format_hotwords(build_hotwords(item, mode=c.hotword_mode, max_n=20, min_syl=2))
        plain = self._decode(self.plain, waves)
        hot4 = self._decode(self.hot4, waves, backup)
        main = self._decode(self.main, waves, hotwords)
        if not len(plain) == len(hot4) == len(main) == len(waves):
            raise ValueError("Incomplete Gip decode")
        result = []
        for p, h, m in zip(plain, hot4, main):
            chosen = fallback(m, fallback(h, p, c.guard_theta), c.guard_theta)
            row = dict(text=normalize_variants(chosen), raw_plain=p, raw_hot4=h,
                       raw_main=m, used_fallback=chosen != m)
            if self.rule_safety:
                row['raw_selected'] = chosen
            result.append(row)
        return result

    def settings(self):
        return dict(model_dir=str(self.model_dir), precision="fp32", method="modified_beam_search", **asdict(self.config))
