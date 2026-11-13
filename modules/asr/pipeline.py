"""Reusable sample-level ASR. No agent, ToolEnv, label access or implicit corpus reads."""
import ast
import os
from copy import deepcopy
import json
from pathlib import Path

from .audio import load_audio, safe_path
from .gip import GipConfig, GipDecoder
from .whisper import WhisperDecoder
from .user_speech import build, coverage_ok, is_agreed, render, render_agree_or_dual


SPEECH_FORMATS = ("diff_v1", "agree_or_dual_v1")


def inference_item(sample):

    context = sample.get("context", {})
    if isinstance(context, str):
        try:
            context = json.loads(context)
        except json.JSONDecodeError:
            context = ast.literal_eval(context)
    if not isinstance(context, dict):
        raise ValueError("context must be a mapping")
    history = []
    for row in sample.get("history", []):
        if row.get("role") == "user":
            history.append(dict(role="user", audio=row["audio"]))
        elif row.get("role") == "assistant":
            history.append({k: deepcopy(row[k]) for k in ("role", "text", "tool_results", "tool_calls") if k in row})
    return dict(id=sample["id"], audio=sample["audio"], history=history,
                context={"user_profile": deepcopy(context.get("user_profile", {}))})


def fuse_turn(session_id, audio, gip, whisper, *, history=False, rule_safety=False, speech_format="diff_v1"):
    if speech_format not in SPEECH_FORMATS:
        raise ValueError(f"speech_format must be one of {SPEECH_FORMATS}")
    if rule_safety and speech_format != "diff_v1":
        raise ValueError("rule_safety supports only the diff_v1 speech format")
    if rule_safety and not isinstance(gip.get('raw_selected'), str):
        raise ValueError('Safe ASR fusion requires explicit selected raw decoder text')
    main = gip['raw_selected'] if rule_safety else gip['text']
    block = build({"main": main, "alt_whisper": whisper}, safe=rule_safety)
    if not coverage_ok(block):
        raise ValueError(f"ASR alignment coverage failed for {session_id}")
    if speech_format == "agree_or_dual_v1":
        return dict(id=session_id, audio=audio, text=main, hypotheses=block["raw"], slots=block["slots"],
                    agreed=is_agreed(block), user_speech=render_agree_or_dual(block, history=history))
    return dict(id=session_id, audio=audio, text=main, hypotheses=block["raw"],
                slots=block["slots"], user_speech=render(block, history=history))


class ASRPipeline:


    def __init__(self, gip_model=None, whisper_model=None, *, gip_config=None, whisper_batch_size=32,
                 gip_decoder=None, whisper_decoder=None, rule_safety=False,
                 whisper_prompt=False, hotword_ner=None, hotword_selector=None, speech_format="diff_v1"):
        if type(rule_safety) is not bool:
            raise ValueError("rule_safety must be a bool")
        if speech_format not in SPEECH_FORMATS:
            raise ValueError(f"speech_format must be one of {SPEECH_FORMATS}")
        if rule_safety and speech_format != "diff_v1":
            raise ValueError("rule_safety supports only the diff_v1 speech format")
        self.rule_safety = rule_safety
        self.speech_format = speech_format
        self.gip_config = gip_config or GipConfig()
        if type(whisper_prompt) is not bool:
            raise ValueError("whisper_prompt must be a bool")
        if (whisper_prompt or hotword_ner is not None) and self.gip_config.hotword_policy != "context_v1":
            raise ValueError("Whisper prompts and NER require context_v1 hotword policy")
        self.whisper_prompt = whisper_prompt
        self.hotword_ner = hotword_ner
        self.hotword_selector = hotword_selector
        if self.gip_config.hotword_policy == "model" and hotword_selector is None:
            raise ValueError("Model hotword policy requires an explicit local selector")
        if hotword_selector is not None and self.gip_config.hotword_policy != "model":
            raise ValueError("Model selector requires model hotword policy")
        if gip_decoder is None and gip_model is None:
            raise ValueError("gip_model is required")
        if whisper_decoder is None and whisper_model is None:
            raise ValueError("whisper_model is required")
        gip_options = dict(rule_safety=rule_safety)
        if hotword_selector is not None:
            gip_options["hotword_selector"] = hotword_selector
        self.gip = gip_decoder if gip_decoder is not None else GipDecoder(gip_model, self.gip_config, **gip_options)
        self.whisper = whisper_decoder if whisper_decoder is not None else WhisperDecoder(whisper_model, whisper_batch_size, rule_safety=rule_safety)

    def transcribe(self, sample, audio_root, *, mounted_split=False):
        item = inference_item(sample)
        audios = [h["audio"] for h in item["history"] if h["role"] == "user"] + [item["audio"]]
        if len(set(audios)) != len(audios):
            raise ValueError("Duplicate audio within a session")
        paths = [safe_path(audio_root, audio) for audio in audios]
        if mounted_split:
            audio_dir = Path(audio_root).resolve() / "audio"
            if any(not path.is_relative_to(audio_dir) for path in paths):
                raise ValueError("ASR path must be under the mounted split's audio directory")
        waves = [load_audio(path) for path in paths]
        if self.gip_config.hotword_policy == "model":
            selection = self.hotword_selector.select(item, mode=self.gip_config.hotword_mode,
                max_n=self.gip_config.max_hotwords)
            gip = self.gip.transcribe(waves, item, selection=selection)
        elif self.gip_config.hotword_policy == "context_v1":
            from .contextual import select_hotwords
            selection = select_hotwords(item, mode=self.gip_config.hotword_mode,
                max_n=self.gip_config.max_hotwords, ner=self.hotword_ner)
            gip = self.gip.transcribe(waves, item, selection=selection)
        else:
            selection = None
            gip = self.gip.transcribe(waves, item)
        if self.whisper_prompt:
            whisper = self.whisper.transcribe(waves, prompt_words=[c.text for c in selection.selected])
        else:
            whisper = self.whisper.transcribe(waves)
        if len(gip) != len(audios) or len(whisper) != len(audios):
            raise ValueError("Incomplete ASR output; no partial session returned")
        return [fuse_turn(item["id"], au, g, w, history=i < len(audios)-1, rule_safety=self.rule_safety,
                          speech_format=self.speech_format)
                for i, (au, g, w) in enumerate(zip(audios, gip, whisper))]

    def settings(self):
        result = dict(gip=self.gip.settings(), whisper=self.whisper.settings(), sources=["main", "alt_whisper"])
        if self.rule_safety:
            result['rule_safety'] = True
        if self.gip_config.hotword_policy != "legacy":
            result['hotword_policy'] = self.gip_config.hotword_policy
            result['whisper_prompt'] = self.whisper_prompt
            result['ner'] = getattr(self.hotword_ner, '__name__', None)
        if self.hotword_selector is not None:
            result['selector'] = self.hotword_selector.settings()
        if self.speech_format != "diff_v1":
            result['speech_format'] = self.speech_format
        return result

    def for_agent(self, audio_root):
        """Callback accepted by V75Agent: sample -> {audio: user_speech block}."""
        def transcriber(sample):
            return {row["audio"]: row["user_speech"] for row in self.transcribe(sample, audio_root, mounted_split=True)}
        if self.rule_safety:
            transcriber.asr_evidence_format = 'raw_preserving_v1'
        return transcriber

    def model_receipts(self):
        """Hash runtime files for the run report; this does not attest training ancestry."""
        from .weights import sha256

        receipts = {}
        for name, decoder in (("gip", self.gip), ("whisper", self.whisper)):
            if not hasattr(decoder, "model_dir"):
                receipts[name] = {"status": "injected_backend_without_weight_identity"}
                continue
            directory = decoder.model_dir
            names = set()
            for pattern in ("*.onnx", "model*.safetensors", "pytorch_model*.bin", "*.index.json"):
                names.update(p.name for p in directory.glob(pattern))
            names.update(n for n in ("config.json", "generation_config.json", "tokens.txt", "bpe.model", "bpe.vocab",
                "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
                "normalizer.json", "added_tokens.json", "special_tokens_map.json") if (directory / n).exists())
            files = []
            for n in sorted(names):
                p = safe_path(directory, n)
                files.append(dict(file=n, bytes=p.stat().st_size, sha256=sha256(p)))
            receipts[name] = {"model_dir": str(directory), "files": files, "scope": "current runtime file bytes"}
        if self.hotword_selector is not None:
            receipts["selector"] = self.hotword_selector.model_receipts()
        return receipts


def transcriber_for_split(split: str, *, rule_safety=False, hotword_selector=None,
                          hotword_method="underthesea", speech_format=None):
    """Bind local checkpoints and the user-selected hotwords to a mounted split."""
    from common.env import REPO_ROOT, data_root
    from .model_hotwords import configured_hotword_selector

    hotword_selector = configured_hotword_selector(hotword_selector, method=hotword_method)
    weights = REPO_ROOT / "weights"
    gip = os.environ.get("ASR_GIP_DIR") or weights / "gipformer_v3_a7"
    whisper = os.environ.get("ASR_WHISPER_DIR") or weights / "whisper_ft_all_v2_20261106"
    speech_format = speech_format or os.environ.get("ASR_SPEECH_FORMAT") or "diff_v1"
    options = dict(rule_safety=rule_safety, speech_format=speech_format)
    if hotword_selector is not None:
        options.update(gip_config=GipConfig(hotword_policy="model"), hotword_selector=hotword_selector)
    return ASRPipeline(gip, whisper, **options).for_agent(data_root() / split)
