import json, math, random, time, os
from pathlib import Path


def _seed():
    import numpy as np, torch
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False; torch.use_deterministic_algorithms(True)


def _decode(model, proc, items, bs=32):
    import torch
    out = []
    for i in range(0, len(items), bs):
        chunk = items[i:i + bs]
        feats = proc.feature_extractor([_wave(r['audio']) for r in chunk], sampling_rate=16000,
                                       return_tensors='pt').input_features.to('cuda', torch.bfloat16)
        with torch.inference_mode():
            ids = model.generate(input_features=feats, language='vi', task='transcribe', num_beams=1,
                                 do_sample=False, max_new_tokens=225, return_timestamps=False)
        for r, s in zip(chunk, proc.batch_decode(ids, skip_special_tokens=True)):
            out.append(dict(r, text=s.strip()))
    return out
