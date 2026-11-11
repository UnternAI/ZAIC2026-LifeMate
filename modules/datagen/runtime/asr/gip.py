from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import signal
import time

from modules.asr.audio import SAMPLE_RATE, load_audio, safe_path


MODEL_FILES = frozenset({"encoder.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt"})


def _permitted_path(value):
    path = Path(value)
    if any(part.lower().endswith("_environment") for part in path.parts):
        raise ValueError("environment paths are forbidden")
    resolved = path.resolve()
    if any(part.lower().endswith("_environment") for part in resolved.parts):
        raise ValueError("environment paths are forbidden")
    return resolved


def file_sha256(path):
    result = hashlib.sha256()
    with _permitted_path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def validate_selection(job):
    if job.get("source_split") != "train":
        raise ValueError("native pilot requires explicit TRAIN source")
    rows = job.get("selected", [])
    if (
        not 1 <= len(rows) <= 12
        or type(job.get("wall_seconds")) is not int
        or not 1 <= job["wall_seconds"] <= 600
        or type(job.get("threads")) is not int
        or not 1 <= job["threads"] <= 4
    ):
        raise ValueError("native pilot resource cap exceeded")
    beam = job.get("beam", 4)
    if type(beam) is not int or not 1 <= beam <= 16:
        raise ValueError("native beam must be an integer from 1 through 16")
    excluded = set(job.get("excluded_ids", []))
    ids = [row["sample_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate selected session")
    for row in rows:
        if row["sample_id"] in excluded or row.get("fold") == "holdout_0":
            raise ValueError("selected session is excluded")
        if re.fullmatch(r"fold\d+", row.get("fold", "")) is None:
            raise ValueError("selected session lacks a fold identity")
        audio = Path(row["audio"])
        if (
            audio.is_absolute()
            or ".." in audio.parts
            or "\\" in row["audio"]
            or any(x.lower().endswith("_environment") for x in audio.parts)
        ):
            raise ValueError("unsafe selected audio path")
    return rows


def decode_job(job_path, out):
    from modules.datagen.runtime.dependencies import verify

    verify()
    started = time.monotonic()
    job_path = _permitted_path(job_path)
    job = json.loads(job_path.read_text())
    selected = validate_selection(job)
    out = _permitted_path(out)
    if out.exists():
        raise ValueError("existing native decode output preserved")
    receipt_path = _permitted_path(job["model_receipt"])
    receipt = json.loads(receipt_path.read_text())
    if receipt.get("kind") != "pretrained_zero_shot_no_competition_finetuning":
        raise ValueError("native pilot requires a pinned pretrained model")
    model = _permitted_path(job["model_dir"])
    names = [asset["file"] for asset in receipt["files"]]
    if len(names) != len(set(names)) or not MODEL_FILES <= set(names):
        raise ValueError(
            "native receipt must pin each required model and vocabulary asset"
        )
    for asset in receipt["files"]:
        path = safe_path(model, asset["file"])
        if path.stat().st_size != asset["size"] or file_sha256(path) != asset["sha256"]:
            raise ValueError("native model or vocabulary checksum mismatch")
    data_root = _permitted_path(job["data_root"])
    for row in selected:
        path = safe_path(data_root, row["audio"])
        if (
            not path.is_relative_to(data_root / "audio")
            or file_sha256(path) != row["audio_sha256"]
        ):
            raise ValueError("selected audio checksum or root mismatch")

    import sherpa_onnx
    import numpy as np

    def deadline(_signum, _frame):
        raise TimeoutError("native CPU decode reached its fixed wall-time cap")

    old_handler = signal.signal(signal.SIGALRM, deadline)
    signal.alarm(max(1, job["wall_seconds"] - int(time.monotonic() - started)))
    records = []
    try:
        decoder = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(model / "encoder.onnx"),
            decoder=str(model / "decoder.onnx"),
            joiner=str(model / "joiner.onnx"),
            tokens=str(model / "tokens.txt"),
            num_threads=job["threads"],
            sample_rate=SAMPLE_RATE,
            feature_dim=80,
            decoding_method="modified_beam_search",
            max_active_paths=job.get("beam", 4),
            blank_penalty=0.0,
        )
        symbols = {
            symbol: int(number)
            for symbol, number in (
                line.rsplit(" ", 1)
                for line in (model / "tokens.txt").read_text().splitlines()
                if line
            )
        }
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("x") as sink:
            for row in selected:
                sample_started = time.monotonic()
                wave = load_audio(safe_path(data_root, row["audio"]), max_seconds=30)
                if len(wave) > 30 * SAMPLE_RATE or not np.isfinite(wave).all():
                    raise ValueError(
                        "pilot audio exceeds thirty seconds or contains invalid samples"
                    )
                stream = decoder.create_stream()
                stream.accept_waveform(SAMPLE_RATE, wave)
                decoder.decode_streams([stream])
                native = stream.result
                pieces = list(native.tokens) if hasattr(native, "tokens") else None
                token_ids = (
                    [symbols[piece] for piece in pieces]
                    if pieces is not None and all(piece in symbols for piece in pieces)
                    else None
                )
                record = {
                    **row,
                    "native_text": native.text,
                    "native_symbols": pieces,
                    "native_token_ids": token_ids,
                    "native_timestamps": list(native.timestamps)
                    if hasattr(native, "timestamps")
                    else None,
                    "elapsed_seconds": time.monotonic() - sample_started,
                    "audio_preprocessing": {
                        "loader": "modules.asr.audio.load_audio",
                        "sample_rate": SAMPLE_RATE,
                        "format": "float32_mono",
                    },
                    "model_receipt_sha256": file_sha256(receipt_path),
                    "selection_sha256": file_sha256(job_path),
                    "training_eligible": False,
                    "source_kind": "native_pretrained_zero_shot",
                    "reference_text_visible": False,
                }
                sink.write(json.dumps(record, ensure_ascii=False) + "\n")
                sink.flush()
                records.append(record)
        status = "completed"
    except Exception:
        status = "blocked_partial"
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)
        report = dict(
            status=locals().get("status", "blocked_partial"),
            decoded=len(records),
            planned=len(selected),
            elapsed_seconds=time.monotonic() - started,
            wall_seconds=job["wall_seconds"],
            threads=job["threads"],
            method="modified_beam_search",
            beam=job.get("beam", 4),
            hotwords=False,
            postprocessing=False,
            sherpa_onnx_version=sherpa_onnx.__version__,
            model_receipt_sha256=file_sha256(receipt_path),
            selection_sha256=file_sha256(job_path),
            code_sha256=file_sha256(__file__),
            training_eligible=False,
            release_status="unknown",
        )
        out.with_suffix(".report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                key: report[key]
                for key in ("status", "decoded", "planned", "elapsed_seconds")
            }
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    decode_job(args.job, args.out)
