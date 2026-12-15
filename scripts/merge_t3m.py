"""Rebuild the released t_3m text checkpoint on CPU from pinned inputs."""

import argparse
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
BASE_REPO = "unsloth/Qwen3.5-4B"
BASE_REVISION = "3764fa359b9082ea5a1e4a5e3ac3aaf6e9671636"

ADAPTER_REPO = "UnternAI/Qwen3.5-4B-LifeMate-t3m-LoRA"
ADAPTER_REVISION = "863672bd60a462cfabfab7c61c1509130d45e18b"


TOKENIZER_SHA256 = {
    "tokenizer.json": "87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4",
    "tokenizer_config.json": "04e9017bf53d513db997ce8a472ec0cef89339c7ab3af449e561af79fd45cb71",
    "chat_template.jinja": "8452ca85cb1e0ff04304c02f417a53305d5ba17f6eb9d5693343ad8355f985a8",
    "vocab.json": "4ab0d5c096294054b66444a116a20baf6e29998fc1fae410ffe4b6fadbc56b5c",
    "merges.txt": "3bd640ba6d8da8f5844f3548b7e2184fc664dd670e1447e425a48dbaaad1ef43",
    "added_tokens.json": "e5f9bfb644ead13bd36dd6cfc41553a93b7c264c0a2e1ac67d033aa8250c8538",
    "special_tokens_map.json": "ce5cbe737f4aacc7696180aac743091101b59e4dc5a338d9fc8a6f716aa513f7",
}


BASE_SHA256 = {
    "config.json": "14687c353af8012cc1b563b3aeeefaa0b78d8780d8ea5270c73fe9fcdb7387f2",
    "model.safetensors.index.json": "cf3f798ee02ba45f9622aa8892a47369ab667d0afbf154ee7c2212de42e6302d",
    "model.safetensors-00001-of-00002.safetensors": "26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61",
    "model.safetensors-00002-of-00002.safetensors": "cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188",
    **TOKENIZER_SHA256,
}


ADAPTER_SHA256 = {
    "adapter_config.json": "7380a8316392deb4332ffdbd7b3dd2b7f612fd115fb382f01a294b1562b2b041",
    "adapter_model.safetensors": "a9f8050a5b4a47647118c32ff0e2c125fef14a74b74bc22dd34b11219ef245a9",
}
MERGED_SHA256 = {
    "merge_manifest.json": "bac03aefad531a3dd23ee681821a36718a118f52e59889809657caf197714047",
    "config.json": "8e2767e931c5381cafcdcc595191d32cdafc51b01a8626d6a7e5db7d55d9efa1",
    "model.safetensors.index.json": "472e592cc4d27534d45423a8d0588df3968cae9cca68247128db95b82d16458c",
    "model-00001.safetensors": "bc71af408ea6e73e6925be19f93f96f25d773c86930220c63fec2d12b2553648",
    "model-00002.safetensors": "3722df328d3d51c9fed438b06df2758a9f1fb7cc0f2f1d3b8d7d9e60ee263543",
    "model-00003.safetensors": "7214e01d44f0b9fec2f15f3a91aa81e4dd3c177e6b0f87d91256bf98a52b5b08",
    "model-00004.safetensors": "e88f770912f96492b58f6fb44f7bc32df75eaf9a83d2f946b83f734d4c8c6751",
    "model-00005.safetensors": "411e2d3f2cd27ef049455a938ade06205d218c61efa529417a62ca510d420db6",
    "model-00006.safetensors": "c81756fe66ded0b04f2d0091ed166df4eecaf6ab101d0bb77e96694989e6e1b1",
    **TOKENIZER_SHA256,
}


def snapshot(repo, revision, checksums):
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError(f"Set the full Hugging Face commit SHA for {repo} or supply a local path")

    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ValueError("Install huggingface_hub to download inputs") from exc
    return Path(snapshot_download(
        repo_id=repo, revision=revision, allow_patterns=list(checksums), token=False,
    ))


def verify_files(directory, checksums):
    for name, expected in checksums.items():
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing required file {path}")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        actual = digest.hexdigest()
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {path}: expected {expected}, got {actual}")


def stage_inputs(source, target, checksums):
    verify_files(source, checksums)
    target.mkdir()


    for name in checksums:
        (target / name).symlink_to((source / name).resolve(strict=True))


def rebuild(base, adapter, output):
    output = output.expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}")


    adapter = adapter.expanduser() if adapter else snapshot(ADAPTER_REPO, ADAPTER_REVISION, ADAPTER_SHA256)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".merge-t3m-", dir=output.parent) as directory:
        work = Path(directory)
        stage_inputs(adapter, work / "adapter", ADAPTER_SHA256)
        base = base.expanduser() if base else snapshot(BASE_REPO, BASE_REVISION, BASE_SHA256)
        stage_inputs(base, work / "base", BASE_SHA256)
        merged = work / "merged"
        subprocess.run(
            [sys.executable, str(ROOT / "training_code/merge_text_lora.py"),
             "--base", str(work / "base"), "--adapter", str(work / "adapter"),
             "--out", str(merged)],
            check=True,
        )
        verify_files(merged, MERGED_SHA256)
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Output already exists: {output}")
        merged.rename(output)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Install torch and safetensors for the merge, and huggingface_hub for downloads.",
    )
    parser.add_argument("--base", type=Path, help="local copy of the pinned base model")
    parser.add_argument("--adapter", type=Path, help="local copy of the released t_3m adapter")
    parser.add_argument("--out", type=Path, default=ROOT / "weights/Qwen3.5-4B-AOD2",
                        help="new directory for the verified checkpoint (default: weights/Qwen3.5-4B-AOD2)")
    args = parser.parse_args(argv)
    try:
        output = rebuild(args.base, args.adapter, args.out)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(f"Verified t_3m checkpoint written to {output}")


if __name__ == "__main__":
    main()
