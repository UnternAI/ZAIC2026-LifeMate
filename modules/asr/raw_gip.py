"""Independent native Gip decoder for the diagnostic raw-ASR comparison."""
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from types import MappingProxyType

from .audio import SAMPLE_RATE, safe_path
from .ner_context import validate_hotwords


@dataclass(frozen=True)
class RawDecode:
    """Native text is local-only; aggregate() intentionally omits it."""
    text: str
    decode_seconds: float
    phrase_count: int

    def aggregate(self):
        return {"decode_seconds": self.decode_seconds, "phrase_count": self.phrase_count}


class RawGipDecoder:
    """One fixed recognizer shared by both arms, with one new stream per call.

    File existence is required here. The paired runner must independently verify
    pinned upstream hashes and file immutability; this class certifies no lineage.
    """
    required_files = ("encoder.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt", "bpe.vocab")
    native_options = MappingProxyType({
        "num_threads": 8, "sample_rate": SAMPLE_RATE, "feature_dim": 80,
        "dither": 0.0, "decoding_method": "modified_beam_search",
        "max_active_paths": 4, "hotwords_file": "", "hotwords_score": 1.5,
        "blank_penalty": 0.0, "modeling_unit": "bpe", "debug": False,
        "provider": "cpu", "model_type": "transducer", "rule_fsts": "",
        "rule_fars": "", "lm": "", "lm_scale": 0.1, "hr_dict_dir": "",
        "hr_rule_fsts": "", "hr_lexicon": "", "lodr_fst": "", "lodr_scale": 0.0,
    })

    def __init__(self, model_dir):
        self.model_dir = Path(model_dir).resolve()
        paths = {name: safe_path(self.model_dir, name) for name in self.required_files}
        for path in paths.values():
            if not path.is_file():
                raise FileNotFoundError(path)
        if version("sherpa-onnx") != "2.0.1":
            raise RuntimeError("raw reset requires sherpa-onnx 2.0.1")
        import sherpa_onnx

        args = dict(self.native_options)
        args.update({k: str(paths[v]) for k, v in {
            "encoder": "encoder.onnx", "decoder": "decoder.onnx", "joiner": "joiner.onnx",
            "tokens": "tokens.txt", "bpe_vocab": "bpe.vocab"}.items()})
        self.recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(**args)

    def decode(self, wave, *, hotwords=""):
        """Decode prepared mono 16 kHz waveform; return native text verbatim."""
        phrase_count = validate_hotwords(hotwords)
        start = perf_counter()
        stream = self.recognizer.create_stream(hotwords=hotwords)
        stream.accept_waveform(SAMPLE_RATE, wave)
        self.recognizer.decode_stream(stream)
        text = stream.result.text
        if not isinstance(text, str):
            raise TypeError("native decoder returned a non-string text")
        return RawDecode(text, perf_counter() - start, phrase_count)

    def settings(self):

        return {**self.native_options, "sherpa_onnx_version": "2.0.1"}
