from __future__ import annotations

import json
import time
from pathlib import Path

from .data import read_wav, user_audio_paths


class Gipformer:


    def transcribe(self, arrays: list, hotwords: list[str | None] | None = None) -> list[str]:

        out = []
        for i in range(0, len(arrays), self.batch_size):
            streams = []
            for k, x in enumerate(arrays[i:i + self.batch_size]):
                hw = hotwords[i + k] if hotwords else None
                s = self.rec.create_stream(hotwords=hw) if hw else self.rec.create_stream()
                s.accept_waveform(16000, x)
                streams.append(s)
            self.rec.decode_streams(streams)
            out += [s.result.text.strip().lower() for s in streams]
        return out

    def close(self):
        del self.rec


def export_bpe_vocab(model_dir: Path) -> Path:

    out = Path(model_dir) / "bpe.vocab"
    if not out.is_file():
        import sentencepiece as spm
        sp = spm.SentencePieceProcessor(model_file=str(Path(model_dir) / "bpe.model"))
        out.write_text("".join(f"{sp.id_to_piece(i)}\t{sp.get_score(i)}\n" for i in range(sp.vocab_size())), encoding="utf-8")
    return out


def build_asr(backend: str, **kw):
    if backend == "gipformer":
        return Gipformer(**kw)
    if backend == "phowhisper":
        return PhoWhisper(**{k: v for k, v in kw.items() if k in ("model", "device", "dtype", "batch_size", "num_beams")})
    raise ValueError(backend)


class PhoWhisper:
    def __init__(self, model: str = "vinai/PhoWhisper-medium", device: str = "cuda", dtype: str = "float16",
                 batch_size: int = 16, num_beams: int = 1):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.torch = torch
        self.device = device if torch.cuda.is_available() or device == "cpu" else "cpu"
        self.dtype = getattr(torch, dtype) if self.device != "cpu" else torch.float32
        self.processor = WhisperProcessor.from_pretrained(model)
        self.model = WhisperForConditionalGeneration.from_pretrained(model, torch_dtype=self.dtype).to(self.device).eval()
        self.batch_size = batch_size
        self.num_beams = num_beams

        self._forced = not getattr(self.model.generation_config, "lang_to_id", None)

    def _generate(self, feats):
        kw = dict(max_new_tokens=220, num_beams=self.num_beams, do_sample=False)
        if not self._forced:
            try:
                return self.model.generate(feats, language="vi", task="transcribe", **kw)
            except (ValueError, KeyError, TypeError):
                self._forced = True
        prompt_ids = self.processor.get_decoder_prompt_ids(language="vi", task="transcribe")
        return self.model.generate(feats, forced_decoder_ids=prompt_ids, **kw)

    def transcribe(self, arrays: list) -> list[str]:
        out = []
        for i in range(0, len(arrays), self.batch_size):
            batch = arrays[i:i + self.batch_size]
            feats = self.processor(batch, sampling_rate=16000, return_tensors="pt").input_features
            feats = feats.to(self.device, self.dtype)
            with self.torch.inference_mode():
                ids = self._generate(feats)
            out += [t.strip() for t in self.processor.batch_decode(ids, skip_special_tokens=True)]
        return out

    def close(self):
        del self.model
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()


def load_cache(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    with open(path, encoding="utf-8") as f:
        return {r["audio"]: r["text"] for r in map(json.loads, f) if r}
