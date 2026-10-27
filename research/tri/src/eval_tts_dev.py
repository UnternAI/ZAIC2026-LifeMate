from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from asr_eval import utt_metrics
from lifemate.asr import Gipformer
from lifemate.data import read_wav


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--model")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    man = [json.loads(l) for l in open(a.manifest, encoding="utf-8")]
    root = a.manifest.parent
    paths = [Path(m["audio_file"]) if Path(m["audio_file"]).is_absolute() else root / m["audio_file"] for m in man]
    asr = Gipformer(**({"model": a.model} if a.model else {}), num_threads=a.threads)
    hyp = asr.transcribe([read_wav(p) for p in paths])
    ms = [utt_metrics(m["spoken_text"], h) for m, h in zip(man, hyp)]
    n = sum(m["n"] for m in ms)
    r = {"tag": a.tag, "utt": len(ms), "wer": 100 * sum(m["err"] for m in ms) / n, "wer_l": 100 * sum(m["err_l"] for m in ms) / n,
         "cser": 100 * sum(m["crit"] for m in ms) / len(ms), "exact": 100 * sum(m["exact"] for m in ms) / len(ms)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(r, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main()
