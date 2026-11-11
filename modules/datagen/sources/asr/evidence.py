from dataclasses import dataclass
import re


@dataclass(frozen=True)
class NativeHypothesis:
    source: str
    family: str
    text: str
    decode_receipt_sha256: str

    def __post_init__(self):
        if self.source not in ("main", "alt_plain", "alt_whisper"):
            raise ValueError("unknown native hypothesis source")
        if self.family not in ("gipformer_rnnt", "whisper_seq2seq"):
            raise ValueError("unsupported native ASR family")
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("native hypothesis text is missing")
        _digest(self.decode_receipt_sha256)


@dataclass(frozen=True)
class RecordedAsrEvidence:
    source_artifact_sha256: str
    fold_manifest_sha256: str
    exclusion_receipt_sha256: str
    model_sha256: str
    tokenizer_assets: tuple[tuple[str, str], ...]
    decode_receipt_sha256: str
    source_audio_key: str
    fold_id: str
    hypotheses: tuple[NativeHypothesis, ...]

    def __post_init__(self):
        for value in (
            self.source_artifact_sha256,
            self.fold_manifest_sha256,
            self.exclusion_receipt_sha256,
            self.model_sha256,
            self.decode_receipt_sha256,
        ):
            _digest(value)
        if (
            not isinstance(self.tokenizer_assets, tuple)
            or not self.tokenizer_assets
            or any(
                not isinstance(pair, tuple) or len(pair) != 2
                for pair in self.tokenizer_assets
            )
        ):
            raise ValueError("tokenizer assets require immutable name/digest pairs")
        names = []
        for name, sha in self.tokenizer_assets:
            if (
                not isinstance(name, str)
                or not name
                or "/" in name
                or "\\" in name
                or name in (".", "..")
            ):
                raise ValueError("tokenizer asset name is invalid")
            names.append(name)
            _digest(sha)
        if len(names) != len(set(names)):
            raise ValueError("duplicate tokenizer asset identity")
        if not isinstance(self.hypotheses, tuple) or not self.hypotheses:
            raise ValueError("native hypotheses require an immutable nonempty tuple")
        if any(not isinstance(h, NativeHypothesis) for h in self.hypotheses):
            raise ValueError("invalid native hypothesis")
        sources = [h.source for h in self.hypotheses]
        if len(sources) != len(set(sources)):
            raise ValueError("native hypothesis sources must be unique")
        if any(
            h.decode_receipt_sha256 != self.decode_receipt_sha256
            for h in self.hypotheses
        ):
            raise ValueError(
                "native hypothesis decode receipt differs from its binding"
            )
        if len({h.family for h in self.hypotheses}) != 1:
            raise ValueError(
                "each model/tokenizer binding describes one native ASR family"
            )
        if not self.source_audio_key or not self.fold_id:
            raise ValueError("source audio and fold identity are required")

    @property
    def training_eligible(self) -> bool:
        return False

    @property
    def release_status(self) -> str:
        return "unknown"
