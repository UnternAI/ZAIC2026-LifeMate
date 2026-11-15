from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

from modules.datagen.sources.asr.base import HISTORY_HEAD
from modules.datagen.sources.asr.base import AsrCacheMiss
from modules.datagen.sources.asr.base import AsrChannelError
from modules.datagen.sources.asr.base import SpeechRender
from modules.datagen.sources.asr.base import classify
from modules.datagen.sources.asr.base import make_render
from modules.datagen.sources.asr.base import parse_block
from modules.datagen.sources.asr.base import render_block
from modules.datagen.sources.asr.base import to_spoken
from modules.datagen.sources.asr.noise_fit import NoiseModel
from modules.datagen.runtime.paths import REPO
from modules.datagen.contracts.episodes.work import Utterance


def load_cache(path: Path) -> dict[str, str]:

    out: dict[str, str] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                out[row["audio"]] = row["text"]
    return out


class CacheChannel:


    name = "cache"

    def __init__(self, block_cache: Path):
        self.blocks = load_cache(Path(block_cache))

    def block(self, audio: str) -> str:
        try:
            return self.blocks[audio]
        except KeyError:
            raise AsrCacheMiss(audio) from None

    def _history(self, audio: str) -> str:

        block = self.block(audio)
        return (
            block
            if block.startswith(HISTORY_HEAD)
            else render_block(parse_block(block), history=True)[0]
        )


class NoiseChannel:


    name = "noise"

    def __init__(self, model: NoiseModel, scale: float | None = None):

        self.model = model
        self.scale = float(model.meta.get("scale", 1.0)) if scale is None else scale

    def _hyps(self, text: str, seed: tuple[int, ...]) -> tuple[dict[str, str], str]:
        clean = to_spoken(text).split()
        draws = self.model.draws(len(clean), seed)
        main = self.model.apply(clean, "main", draws, self.scale)
        alt = self.model.apply(clean, "alt_whisper", draws, self.scale)
        alt_raw = text if alt == clean else (" ".join(alt).capitalize() + ".")
        return {"main": " ".join(main), "alt_whisper": alt_raw}, " ".join(clean)

    def render(
        self,
        utt: Utterance,
        history_texts: Sequence[str],
        seed: int,
        *,
        history_audio: Sequence[str] = (),
    ) -> SpeechRender:
        hyps, clean = self._hyps(utt.audio_text, (seed, 0))
        hist = tuple(
            render_block(self._hyps(t, (seed, k + 1))[0], history=True)[0]
            for k, t in enumerate(history_texts)
        )
        return make_render(hyps, hist, clean)


class JointNoiseChannel:


    name = "noise"


    def _hyps(self, text: str, seed: tuple[int, ...], scale: float | None = None) -> tuple[dict[str, str], str]:
        from modules.datagen.sources.asr.noise_joint import lines

        main, alt, clean = lines(self.model, text, seed, self.scale if scale is None else scale)
        return {"main": main, "alt_whisper": alt}, clean

    def render(
        self,
        utt: Utterance,
        history_texts: Sequence[str],
        seed: int,
        *,
        history_audio: Sequence[str] = (),
        mix_seed: int | None = None,
        mix_release: bool = False,
    ) -> SpeechRender:

        scale = self.scale
        if scale > 0 and self.session_shape > 0:
            import numpy as np


            rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence((seed, 0xD3))))
            scale *= float(rng.gamma(self.session_shape, 1.0 / self.session_shape))
        if self.case_mix is not None:
            ms = seed if mix_seed is None else mix_seed
            return self._render_mixed(utt.audio_text, tuple(history_texts), seed, scale, ms, mix_release)
        hyps, clean = self._hyps(utt.audio_text, (seed, 0), scale)
        earlier = scale * self.history_scale
        hist = tuple(
            render_block(self._hyps(t, (seed, k + 1), earlier)[0], history=True)[0]
            for k, t in enumerate(history_texts)
        )
        return make_render(hyps, hist, clean)

    def _render_mixed(
        self, text: str, history_texts: tuple[str, ...], seed: int, scale: float, mix_seed: int, release: bool
    ) -> SpeechRender:

        from modules.datagen.sources.asr.case_mix import draw_turn

        mix = self.case_mix
        hyps, clean, final = draw_turn(mix, self._hyps, text, seed, 0, scale, "final", mix_seed, release=release)
        earlier = scale * self.history_scale
        hist, records = [], [final]
        for k, t in enumerate(history_texts):
            h, _, rec = draw_turn(mix, self._hyps, t, seed, k + 1, earlier, "history", mix_seed, release=release)
            hist.append(render_block(h, history=True)[0])
            records.append(rec)
        self._records.put((text, history_texts, int(seed), int(mix_seed), bool(release)), tuple(records))
        return make_render(hyps, tuple(hist), clean)

    def records(
        self,
        utt: Utterance,
        history_texts: Sequence[str],
        seed: int,
        *,
        mix_seed: int | None = None,
        mix_release: bool = False,
    ) -> tuple:

        if self.case_mix is None:
            return ()
        ms = seed if mix_seed is None else mix_seed
        key = (utt.audio_text, tuple(history_texts), int(seed), int(ms), bool(mix_release))
        if self._records.get(key) is None:
            self.render(utt, history_texts, seed, mix_seed=ms, mix_release=mix_release)
        return self._records.get(key)


def noise_channel(path: Path, case_mix=None):

    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if doc.get("kind") == "joint":
        from modules.datagen.sources.asr.noise_joint import JointNoiseModel

        return JointNoiseChannel(JointNoiseModel.from_json(doc), case_mix=case_mix)
    if case_mix is not None:
        raise AsrChannelError("asr.case_mix needs a joint noise model (`fit-noise` with options.joint)")
    return NoiseChannel(NoiseModel.from_json(doc))


class TtsAsrChannel:


    name = "tts_asr"

    def __init__(self, tts: str | None, gip_dir: Path | None, whisper_dir: Path | None):
        if not (tts and gip_dir and whisper_dir):
            raise AsrChannelError(
                "TtsAsrChannel is off: set asr.tts and both ASR model dirs to enable it"
            )
        compliance = REPO / "docs" / "compliance.md"
        text = (
            compliance.read_text(encoding="utf-8").lower()
            if compliance.is_file()
            else ""
        )
        if not any(tts.lower() in ln and "licen" in ln for ln in text.splitlines()):
            raise AsrChannelError(
                f"docs/compliance.md has no licence entry for TTS {tts!r}"
            )
        self.tts, self.gip_dir, self.whisper_dir = tts, Path(gip_dir), Path(whisper_dir)

    def render(
        self,
        utt: Utterance,
        history_texts: Sequence[str],
        seed: int,
        *,
        history_audio: Sequence[str] = (),
    ) -> SpeechRender:
        raise NotImplementedError("TTS->ASR synthesis is not wired in this build")
