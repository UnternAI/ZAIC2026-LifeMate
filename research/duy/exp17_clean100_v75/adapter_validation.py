from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Callable, Any


def preflight_and_serve(lora_path: str, expected_sha256: str, serve_fn: Callable[[], Any]) -> dict:
    if not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256):
        raise ValueError("expected adapter SHA-256 must be 64 hexadecimal characters")
    root = Path(lora_path)
    weights = root / "adapter_model.safetensors"
    config_path = root / "adapter_config.json"
    if not weights.is_file():
        raise FileNotFoundError(f"adapter weights missing: {weights}")
    if not config_path.is_file():
        raise FileNotFoundError(f"adapter config missing: {config_path}")
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    if digest.lower() != expected_sha256.lower():
        raise ValueError(f"adapter SHA-256 mismatch: expected {expected_sha256}, found {digest}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    rank = config.get("r")
    if rank != 16:
        raise ValueError(f"adapter config rank must be 16, found {rank!r}")
    info = {"adapter_path": str(root), "adapter_sha256": digest, "rank": rank}
    serving = serve_fn()
    return {**info, "serving": serving}
