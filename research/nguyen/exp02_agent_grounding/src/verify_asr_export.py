from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import unicodedata

from lifemate.asr import load_cache
from lifemate.data import load_split, read_wav, user_audio_paths
from lifemate.textnorm import align, key, norm


def selected_audio(root: Path, ids_file: Path, limit: int) -> list[str]:
    ids = set(ids_file.read_text(encoding="utf-8").split())
    if not ids:
        raise ValueError("empty dev IDs")
    items = load_split(root, "train")
    unknown = ids - {x["id"] for x in items}
    if unknown:
        raise ValueError(f"{len(unknown)} IDs are absent from train")
    paths = list(dict.fromkeys(p for x in sorted(items, key=lambda x: x["id"]) if x["id"] in ids
                              for p in user_audio_paths(x)))
    if len(paths) < limit:
        raise ValueError(f"dev has {len(paths)} utterances, fewer than requested {limit}")
    return paths[:limit]


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).lower().split())


def compare(paths: list[str], pytorch: dict, onnx: dict) -> dict:
    missing_pt = sum(p not in pytorch for p in paths)
    missing_onnx = sum(p not in onnx for p in paths)
    if missing_pt or missing_onnx:
        raise ValueError(f"incomplete parity coverage: PyTorch missing {missing_pt}, ONNX missing {missing_onnx}")
    raw_equal = normalized_equal = edits = tokens = 0
    for p in paths:
        pt, ox = pytorch[p], onnx[p]
        raw_equal += canonical(pt) == canonical(ox)
        left, right = norm(pt), norm(ox)
        operations = align(left, right, key)
        distance = sum(op != "=" for op, _, _ in operations)
        normalized_equal += distance == 0
        edits += distance
        tokens += len(left)
    return {"utterances": len(paths), "exact_matches": raw_equal, "normalized_matches": normalized_equal,
            "exact_match_pct": 100 * raw_equal / len(paths),
            "normalized_match_pct": 100 * normalized_equal / len(paths),
            "cross_decoder_word_edits": edits, "pytorch_normalized_words": tokens,
            "cross_decoder_word_difference_pct": 100 * edits / max(tokens, 1),
            "interpretation": "transcript agreement only; not a proof of numerical graph equivalence"}


if __name__ == "__main__":
    main()
