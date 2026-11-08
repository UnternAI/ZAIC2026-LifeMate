from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path
from typing import Any


PIN_METADATA = "tokenizer_pin.json"
END = "<|im_end|>"


def _digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


class PinnedRenderer:


    def _encode(self, text: str) -> list[int]:
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def count_reasoning(self, text: str) -> int:

        if not isinstance(text, str):
            raise ValueError("reasoning must be text")
        return len(self._encode(text))
