import json
import sys
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import hashlib
import importlib.util
import argparse


sys.path[:0] = [str(TRI / 'src'), str(REPO), str(DATA / 'train')]
parser = argparse.ArgumentParser()
parser.add_argument('--metric-dir', type=Path, required=True, help='Pinned asr_eval.py and textnorm.py directory')
args = parser.parse_args()
spec = importlib.util.spec_from_file_location('lifemate.textnorm', args.metric_dir/'textnorm.py')
module = importlib.util.module_from_spec(spec)
sys.modules['lifemate.textnorm'] = module
spec.loader.exec_module(module)
sys.path.insert(0, str(args.metric_dir))
from asr_eval import utt_metrics, context_tokens, _turns, ALL_CATS
from lifemate.asr import load_cache
from common.scoring import score_sample, behaviour
from zaic_tools import ToolEnv
from lifemate.textnorm import norm
import unicodedata

def distance(a, b):

    previous = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(current[-1]+1, previous[j]+1, previous[j-1]+(x != y)))
        previous = current
    return previous[-1]

def extended_metrics(ref, hyp, ctx):
    m = utt_metrics(ref, hyp, ctx)

    r = unicodedata.normalize('NFC', ''.join(norm(ref)))
    h = unicodedata.normalize('NFC', ''.join(norm(hyp)))
    m.update(chars=len(r), char_errors=distance(r, h), exact_strict=int(m['err']==0))
    return m

def rows(p):
    return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]

def summary(rs, tag):
    ms = [r[tag] for r in rs]
    n = sum(m['n'] for m in ms)
    return dict(utterances=len(ms), words=n, errors=sum(m['err'] for m in ms),
                wer=100*sum(m['err'] for m in ms)/max(n, 1),
                cser=100*sum(m['crit'] for m in ms)/max(len(ms), 1),
                exact=100*sum(m['exact'] for m in ms)/max(len(ms), 1),
                exact_strict=100*sum(m['exact_strict'] for m in ms)/max(len(ms), 1),
                exact_strict_count=sum(m['exact_strict'] for m in ms),
                chars=sum(m['chars'] for m in ms), char_errors=sum(m['char_errors'] for m in ms),
                cer=100*sum(m['char_errors'] for m in ms)/max(sum(m['chars'] for m in ms), 1),
                critical_utterances=sum(m['crit'] for m in ms),
                operations=dict(Counter(op for m in ms for op, _, _ in m['ops'] if op != '=')),
                categories={c: dict(tokens=sum(m['cat_tot'][c] for m in ms),
                                    errors=sum(m['cat_err'][c] for m in ms),
                                    introduced=sum(m['ins'].get(c, 0) for m in ms)) for c in ALL_CATS})


if __name__=='__main__':
    main()
