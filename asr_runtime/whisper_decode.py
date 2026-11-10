import argparse
import json
import os
from pathlib import Path


class WhisperDecoder:
    def __init__(self, path):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is required for Whisper')
        self.model = WhisperForConditionalGeneration.from_pretrained(
            path, local_files_only=True, torch_dtype=torch.bfloat16).cuda().eval()
        self.processor = WhisperProcessor.from_pretrained(path, local_files_only=True)
        self.model.generation_config.forced_decoder_ids = None

    def decode(self, waves):
        import numpy as np
        import torch

        for wave in waves:
            if wave.ndim != 1 or not 0 < len(wave) <= 30 * 16000 or not np.isfinite(wave).all():
                raise ValueError('Whisper input must be finite mono audio, duration (0, 30] seconds')
        features = self.processor.feature_extractor(waves, sampling_rate=16000, return_tensors='pt').input_features
        previous = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            with torch.inference_mode():
                ids = self.model.generate(input_features=features.to('cuda', torch.bfloat16),
                                          language='vi', task='transcribe', num_beams=1, do_sample=False,
                                          max_new_tokens=225, return_timestamps=False)
        finally:
            torch.use_deterministic_algorithms(previous)
        return [text.strip() for text in self.processor.batch_decode(ids, skip_special_tokens=True)]


if __name__ == '__main__':
    main()
