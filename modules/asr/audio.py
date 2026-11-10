"""Audio loading and path boundaries shared by the offline ASR decoders."""
from pathlib import Path

SAMPLE_RATE = 16000


def safe_path(root, relative):
    """Resolve only files inside the supplied root, never environment directories."""
    root = Path(root).resolve()
    raw = str(relative).replace("\\", "/")
    if any(p.lower().endswith("_environment") for p in raw.split("/")):
        raise ValueError("Environment paths are forbidden")
    candidate = (root / raw).resolve()
    if not candidate.is_relative_to(root) or any(p.lower().endswith("_environment") for p in candidate.parts):
        raise ValueError("Path escapes its root or enters an environment directory")
    return candidate


def load_audio(path, *, max_seconds=30):

    import numpy as np
    import soundfile as sf

    wave, sr = sf.read(str(path), dtype="float32")
    if wave.ndim > 1:
        wave = wave.mean(axis=1, dtype="float32")
    if not len(wave) or sr <= 0 or not np.isfinite(wave).all():
        raise ValueError("Audio must be finite and nonempty")
    if len(wave) / sr > max_seconds:
        raise ValueError(f"Audio exceeds {max_seconds} seconds; chunking is not part of this recipe")
    if sr != SAMPLE_RATE:
        n = int(round(len(wave) * SAMPLE_RATE / sr))
        wave = np.interp(np.linspace(0, len(wave) - 1, n), np.arange(len(wave)), wave).astype("float32")
    if not len(wave):
        raise ValueError("Audio is empty after resampling")
    return wave
