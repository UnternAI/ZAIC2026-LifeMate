import difflib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import soundfile as sf
from lifemate.asr import Gipformer
from textnorm_frozen import norm

sys.stdout.reconfigure(encoding='utf-8')


total = len(rows)
rows = sorted((r for r in rows if r['dur'] <= 20), key=lambda r: r['dur'])

keep, ratios = [], []
for i in range(0, len(rows), 4):
    chunk = rows[i:i + 4]
    xs = [sf.read(str(D / r['audio_file']), dtype='float32')[0] for r in chunk]
    for r, h in zip(chunk, m.transcribe(xs)):
        q = difflib.SequenceMatcher(None, norm(r['spoken_text']), norm(h)).ratio()
        ratios.append(q)
        if q >= .90:
            keep.append(r)
tmp = D / 'manifest.jsonl.tmp'
with open(tmp, 'w', encoding='utf-8') as f:
    for r in keep:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')


print('TTS_FILTER_DONE', flush=True)
