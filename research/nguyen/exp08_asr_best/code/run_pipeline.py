import hashlib, json, sys, time, zipfile
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]

sys.path.insert(0, str(MH)); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'modal_lifemate'))
from user_speech import build
from speech_check import check, evidence_for_item
from term_control import Lexicon
from agent_arch.data import input_bundle, norm_audio

jl = lambda p: [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]
OUT = HERE / 'out'; OUT.mkdir(exist_ok=True)


if __name__ == '__main__':
    run(sys.argv[1])
