import json, random, sys
from pathlib import Path
import soundfile as sf

root, out = Path(sys.argv[1]), Path(sys.argv[2])
dev_n = int(sys.argv[sys.argv.index("--dev") + 1]) if "--dev" in sys.argv else 0

items = []
for r in rows:
    turns = [(h["audio"], h["audio_text"], f"u{i}") for i, h in enumerate([h for h in r["history"] if h["role"] == "user"], 1)]
    turns.append((r["audio"], r["audio_text"], "final"))
    for audio, text, tag in turns:
        p = root / "train" / audio
        info = sf.info(str(p))
        items.append({"utt": f"{r['id']}:{tag}", "sample": r["id"], "turn": tag, "audio": str(p), "text": text,
                      "dur": round(info.frames / info.samplerate, 3), "sr": info.samplerate})
with open(out, "w", encoding="utf-8", newline="\n") as f:
    for it in items:
        f.write(json.dumps(it, ensure_ascii=False) + "\n")
print(f"{len(items)} turns, {sum(i['dur'] for i in items) / 3600:.2f} h audio -> {out}")
