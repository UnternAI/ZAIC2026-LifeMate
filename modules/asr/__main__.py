import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import time

from . import ASRPipeline, GipConfig


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--audio-root", type=Path, required=True)
    ap.add_argument("--gip-model", type=Path, required=True)
    ap.add_argument("--whisper-model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--whisper-batch-size", type=int, default=32)
    ap.add_argument("--rule-safety", action="store_true", help="Preserve raw ASR differences; opt-in format")
    ap.add_argument("--hotword-policy", choices=("legacy", "context_v1"), default="legacy")
    ap.add_argument("--hotword-mode", choices=("none", "history", "history+profile"), default="history+profile")
    ap.add_argument("--whisper-prompt", action="store_true")
    ap.add_argument("--ner", choices=("underthesea",))
    args = ap.parse_args()
    from .contextual import underthesea_entities
    pipeline = ASRPipeline(args.gip_model, args.whisper_model,
        gip_config=GipConfig(threads=args.threads, hotword_policy=args.hotword_policy, hotword_mode=args.hotword_mode),
        whisper_batch_size=args.whisper_batch_size, rule_safety=args.rule_safety,
        whisper_prompt=args.whisper_prompt, hotword_ner=underthesea_entities if args.ner else None)
    report = run(args.items, args.out, pipeline, args.audio_root)
    print(json.dumps({k: report[k] for k in ("sessions", "turns", "output_sha256", "repeat_first_session")}))


if __name__ == "__main__":
    main()
