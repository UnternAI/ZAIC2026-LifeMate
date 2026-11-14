import os
from pathlib import Path
import random

from .audio import SAMPLE_RATE, safe_path


PRECISIONS = {"bf16": "bfloat16", "bfloat16": "bfloat16", "fp32": "float32", "float32": "float32"}


def whisper_precision(value=None) -> str:
    """torch dtype name of the Whisper weights and features: the argument, else ASR_WHISPER_DTYPE, else bfloat16."""
    v = str(value or os.environ.get("ASR_WHISPER_DTYPE") or "bf16").strip().lower()
    if v not in PRECISIONS:
        raise ValueError(f"Whisper precision must be one of {sorted(PRECISIONS)}, got {v!r}")
    return PRECISIONS[v]


class WhisperDecoder:
    seed = 20261106

    def __init__(self, model_dir, batch_size=32, *, rule_safety=False, precision=None):
        if type(rule_safety) is not bool:
            raise ValueError("rule_safety must be a bool")
        self.rule_safety = rule_safety
        if batch_size <= 0:
            raise ValueError("Whisper batch_size must be positive")
        self.model_dir = Path(model_dir).resolve()
        if not safe_path(self.model_dir, "config.json").is_file():
            raise FileNotFoundError(self.model_dir / "config.json")
        self.batch_size = batch_size
        self.precision = whisper_precision(precision)
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                          CUBLAS_WORKSPACE_CONFIG=":4096:8", TOKENIZERS_PARALLELISM="false")
        import numpy as np
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        if not torch.cuda.is_available():
            raise RuntimeError("Whisper requires CUDA; CPU fallback is disabled")
        self.torch = torch
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(True)
        self.model = WhisperForConditionalGeneration.from_pretrained(
            self.model_dir, local_files_only=True, torch_dtype=getattr(torch, self.precision)).cuda().eval()
        self.processor = WhisperProcessor.from_pretrained(self.model_dir, local_files_only=True)
        self.model.generation_config.forced_decoder_ids = None

    def prompt_ids(self, words):
        """Fit whole entities within the remaining decoder context, never cut one."""
        budget = min(128, self.model.config.max_target_positions - 225 - 4)
        if budget <= 1:
            raise ValueError("No decoder context remains for Whisper prompting")
        kept, result = [], None
        for word in words:
            if not isinstance(word, str) or not word.strip():
                continue
            candidate = self.processor.get_prompt_ids(", ".join(kept + [word]), return_tensors="pt")
            if candidate.ndim != 1:
                raise ValueError("Whisper prompt IDs must be rank one")
            if candidate.numel() <= budget:
                kept.append(word)
                result = candidate
        return result.to("cuda") if result is not None else None

    def transcribe(self, waves, *, prompt_words=None):
        import numpy as np

        if any(w.ndim != 1 or not 0 < len(w) <= 30 * SAMPLE_RATE or not np.isfinite(w).all() for w in waves):
            raise ValueError("Whisper requires finite mono 16 kHz audio of duration (0, 30] seconds")
        result = []
        torch = self.torch
        prompt = self.prompt_ids(prompt_words) if prompt_words else None
        dtype = getattr(torch, getattr(self, "precision", "bfloat16"))
        for start in range(0, len(waves), self.batch_size):
            features = self.processor.feature_extractor(waves[start:start + self.batch_size],
                sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features
            with torch.inference_mode():
                kwargs = dict(input_features=features.to("cuda", dtype), language="vi",
                    task="transcribe", num_beams=1, do_sample=False, max_new_tokens=225, return_timestamps=False)
                if prompt is not None:
                    kwargs["prompt_ids"] = prompt
                ids = self.model.generate(**kwargs)
            if getattr(self, 'rule_safety', False):
                result.extend(self.processor.batch_decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False))
            else:
                result.extend(t.strip() for t in self.processor.batch_decode(ids, skip_special_tokens=True))
        if len(result) != len(waves):
            raise ValueError("Incomplete Whisper decode")
        return result

    def settings(self):
        return dict(model_dir=str(self.model_dir), batch_size=self.batch_size, seed=self.seed,
                    precision=getattr(self, "precision", "bfloat16"),
                    method="greedy", num_beams=1, do_sample=False, max_new_tokens=225, language="vi",
                    task="transcribe", return_timestamps=False)
