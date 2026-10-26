import json, os, sys
import soundfile as sf

root, split, out = sys.argv[1], sys.argv[2], sys.argv[3]
rows = [json.loads(l) for l in open(os.path.join(root, split, f"{split}.jsonl"), encoding="utf-8") if l.strip()]
n = 0
with open(out, "w", encoding="utf-8", newline="\n") as f:
    for r in rows:
        users = [h for h in r["history"] if h["role"] == "user"]
        turns = [(h["audio"], f"u{i}") for i, h in enumerate(users, 1)] + [(r["audio"], "final")]
        for audio, tag in turns:
            p = os.path.abspath(os.path.join(root, split, audio))
            info = sf.info(p)
            f.write(json.dumps({"utt": f"{r['id']}:{tag}", "audio": p, "dur": round(info.frames / info.samplerate, 3), "text": ""}, ensure_ascii=False) + "\n")
            n += 1
print(f"{n} turns from {len(rows)} samples -> {out}")
