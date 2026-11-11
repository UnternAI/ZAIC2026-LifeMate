from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from modules.datagen.sft.build import jl
from modules.datagen.sft.layer import make_layer


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", choices=["temporal", "fidelity"], required=True)
    ap.add_argument("--packet", type=Path, required=True)
    ap.add_argument("--samples", type=Path, required=True, help="teacher samples_all.jsonl (every attempt)")
    ap.add_argument("--base", type=Path, required=True, help="built SFT file holding the step prompts (sft_v75.jsonl)")
    ap.add_argument("--name", required=True, help="packet name in the layer (priority key of build_sft.py)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hammer-prompts", type=Path)
    ap.add_argument("--student-pass", type=Path)
    a = ap.parse_args(argv)
    stats = make_layer(a.kind, a.packet, a.samples, jl(a.base), a.out, a.name, a.hammer_prompts, a.student_pass)
    print(json.dumps(dict(sorted(stats.items())), ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
