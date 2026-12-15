"""Fetch the LifeMate ASR pair and prepare the text model for offline inference."""

import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

if __package__:
    from . import merge_t3m
else:
    import merge_t3m


def install_asr(root, name, spec):
    target = root / name
    hashes = spec["sha256"]
    if not target.exists():
        source = merge_t3m.snapshot(spec["repo"], spec["revision"], hashes)
        root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root) as tmp:
            staged = Path(tmp) / name
            staged.mkdir()
            for filename in hashes:
                shutil.copyfile(source / filename, staged / filename)
            merge_t3m.verify_files(staged, hashes)
            staged.rename(target)
    else:
        merge_t3m.verify_files(target, hashes)
    print(f"Verified {target}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asr-only", action="store_true", help="skip the 4B model")
    parser.add_argument("--adapter", type=Path, help="local t_3m LoRA directory")
    parser.add_argument("--base", type=Path, help="local pinned Qwen3.5-4B snapshot")
    args = parser.parse_args()
    root = merge_t3m.ROOT / "weights"
    specs = json.loads(Path(__file__).with_name("asr_weights.json").read_text())
    for name, spec in specs.items():
        install_asr(root, name, spec)
    if not args.asr_only:
        output = root / "Qwen3.5-4B-AOD2"
        if output.exists():
            merge_t3m.verify_files(output, merge_t3m.MERGED_SHA256)
        else:
            merge_t3m.rebuild(args.base, args.adapter, output)
        print(f"Verified {output}")


if __name__ == "__main__":
    main()
