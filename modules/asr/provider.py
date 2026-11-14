from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from asr_runtime.gip.run_asr import (
    Gipformer,
    fallback,
    load_audio,
    normalize_variants,
)
from common.env import REPO_ROOT, data_root


def parallel_enabled() -> bool:
    return os.environ.get("ASR_PARALLEL", os.environ.get("HAU_ASR_PARALLEL", "1")).strip().lower() not in ("0", "off", "false", "no")


class EnsembleASRProvider:
    def __init__(self, *, rule_safety=False, hotword_selector=None, hotword_method="underthesea", speech_format=None):
        if type(rule_safety) is not bool:
            raise ValueError('rule_safety must be a bool')
        self.rule_safety = rule_safety
        self.speech_format = speech_format or os.environ.get("ASR_SPEECH_FORMAT") or "diff_v1"
        self.hotword_selector = hotword_selector
        if hotword_method not in {"underthesea", "legacy"}:
            raise ValueError("hotword_method must be underthesea or legacy")
        if hotword_method == "legacy" and hotword_selector is not None:
            raise ValueError("Legacy hotwords cannot use an injected model selector")
        self.hotword_method = hotword_method

    def setup(self, split: str) -> None:
        from modules.asr.model_hotwords import configured_hotword_selector
        from modules.asr.pipeline import SPEECH_FORMATS

        if self.speech_format not in SPEECH_FORMATS:
            raise ValueError(f"speech_format must be one of {SPEECH_FORMATS}")
        if self.rule_safety and self.speech_format != "diff_v1":
            raise ValueError("rule_safety supports only the diff_v1 speech format")
        self.hotword_selector = configured_hotword_selector(
            self.hotword_selector, method=self.hotword_method)
        if self.rule_safety:
            from modules.asr import transcriber_for_split
            options = dict(rule_safety=True, hotword_method=self.hotword_method, speech_format=self.speech_format)
            if self.hotword_selector is not None:
                options["hotword_selector"] = self.hotword_selector
            self._safe_transcriber = transcriber_for_split(split, **options)
            self.asr_evidence_format = 'raw_preserving_v1'
            return
        import numpy as np
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.root = data_root() / split
        config_path = REPO_ROOT / "asr_runtime" / "gip" / "config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        model_dir = (config_path.parent / config["model_dir"]).resolve()
        self.config = config
        self.stats = {"đưa về mono": 0, "đổi tần số lấy mẫu": 0}
        self.plain = Gipformer(model_dir, 8, False, 0, config["backup_beam"], 0.0)
        self.hot = Gipformer(model_dir, 8, True, config["backup_score"], config["backup_beam"], 0.0)
        self.main = Gipformer(model_dir, 8, True, config["score"], config["beam"], config["blank_penalty"])
        whisper_dir = REPO_ROOT / "weights" / "whisper_ft_all_v2_20261106"
        if not torch.cuda.is_available():
            raise RuntimeError("Whisper v2 refuses CPU")
        torch.manual_seed(20261106)
        torch.cuda.manual_seed_all(20261106)
        from modules.asr.whisper import whisper_precision

        self.whisper_precision = whisper_precision()
        self.whisper = WhisperForConditionalGeneration.from_pretrained(
            whisper_dir, local_files_only=True, torch_dtype=getattr(torch, self.whisper_precision)
        ).cuda().eval()
        self.processor = WhisperProcessor.from_pretrained(whisper_dir, local_files_only=True)
        self.whisper.generation_config.forced_decoder_ids = None
        self._np = np

    def transcribe(self, sample: dict) -> dict[str, str]:
        if self.rule_safety:
            return self._safe_transcriber(sample)
        from modules.agent.v9.data import user_audio_paths
        from modules.asr.user_speech import attach_blocks

        audios = user_audio_paths(sample)
        waves = [load_audio(self.root / audio, self.stats) for audio in audios]
        hypotheses = {}
        if parallel_enabled():
            for audio, (gip_text, whisper_text) in zip(audios, self._decode_overlapped(sample, waves)):
                hypotheses[audio] = {"main": gip_text, "alt_whisper": whisper_text}
        else:
            for audio, wave, gip_text in zip(audios, waves, self._gip(sample, waves)):
                hypotheses[audio] = {"main": gip_text, "alt_whisper": self._whisper(wave)}
        if self.speech_format == "agree_or_dual_v1":
            from modules.asr.pipeline import fuse_turn

            if len(set(audios)) != len(audios):
                raise ValueError("Duplicate audio within a session")
            if any(not isinstance(hypotheses.get(audio, {}).get(source), str)
                   for audio in audios for source in ("main", "alt_whisper")):
                raise ValueError("Every audio needs main and alt_whisper hypotheses")
            return {audio: fuse_turn(sample["id"], audio, {"text": hypotheses[audio]["main"]},
                                     hypotheses[audio]["alt_whisper"], history=i < len(audios) - 1,
                                     speech_format=self.speech_format)["user_speech"]
                    for i, audio in enumerate(audios)}
        attached = attach_blocks(sample, hypotheses)
        turns = [h for h in attached.get("history", []) if h.get("role") == "user"] + [attached]
        return {turn["audio"]: turn["user_speech"] for turn in turns}

    def _decode_overlapped(self, sample, waves):
        """Gipformer (worker thread) next to Whisper (this thread). Returns (gip, whisper) pairs in audio order.

        The sequential path runs Gipformer first, so its error wins; Whisper's error counts only for an
        audio the sequential path would have reached. The worker is joined before returning or raising."""
        whisper, error = [], None
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="hau-gip") as pool:
            gip = pool.submit(self._gip, sample, waves)
            try:
                for wave in waves:
                    whisper.append(self._whisper(wave))
            except Exception as exc:
                error = exc
            texts = gip.result()
        reached = min(len(waves), len(texts))
        if error is not None and len(whisper) < reached:
            raise error
        return list(zip(texts[:reached], whisper[:reached]))

    def _gip(self, sample, waves):
        config = self.config
        from hotwords import build_hotwords, format_hotwords

        if self.hotword_selector is None:
            hw_main = format_hotwords(build_hotwords(
                sample, mode=config["hotword_mode"], max_n=config["max_hotwords"], min_syl=config["min_syllables"]))
            hw_back = format_hotwords(build_hotwords(sample, mode=config["hotword_mode"], max_n=20, min_syl=2))
        else:
            selection = self.hotword_selector.select(sample, mode=config["hotword_mode"], max_n=config["max_hotwords"])
            hw_main = format_hotwords(selection.words)
            hw_back = format_hotwords(selection.backup_words)
        if parallel_enabled():

            with ThreadPoolExecutor(max_workers=3, thread_name_prefix="hau-gip-pass") as pool:
                passes = [pool.submit(self.plain.transcribe, waves),
                          pool.submit(self.hot.transcribe, waves, hw_back),
                          pool.submit(self.main.transcribe, waves, hw_main)]
            plain, hot, main = (p.result() for p in passes)
        else:
            plain, hot, main = (
                self.plain.transcribe(waves),
                self.hot.transcribe(waves, hw_back),
                self.main.transcribe(waves, hw_main),
            )
        texts = []
        for plain_text, hot_text, main_text in zip(plain, hot, main):
            base = fallback(hot_text, plain_text, config["guard_theta"])
            chosen = fallback(main_text, base, config["guard_theta"])
            text = normalize_variants(chosen) if "variants" in config["post"] else chosen
            texts.append(text)
        return texts

    def _whisper(self, wave):
        import torch

        sr = 16000
        if not 0 < len(wave) <= 30 * sr or not self._np.isfinite(wave).all():
            raise ValueError("Whisper input must be finite mono 16 kHz audio, duration (0, 30] seconds")
        features = self.processor.feature_extractor([wave], sampling_rate=sr, return_tensors="pt").input_features
        with torch.inference_mode():
            ids = self.whisper.generate(
                input_features=features.to("cuda", getattr(torch, getattr(self, "whisper_precision", "bfloat16"))),
                language="vi",
                task="transcribe",
                num_beams=1,
                do_sample=False,
                max_new_tokens=225,
                return_timestamps=False,
            )
        return self.processor.batch_decode(ids, skip_special_tokens=True)[0].strip()


HauASR = EnsembleASRProvider
