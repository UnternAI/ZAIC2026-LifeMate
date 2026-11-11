import hashlib
from pathlib import Path


def tokenizer_settings(path, expected=BASELINE_TOKENIZER_SHA256):
    root = Path(path)
    if set(expected) != set(BASELINE_TOKENIZER_SHA256):
        raise ValueError('expected hashes must cover all three tokenizer files')
    actual = {}
    for name, digest in expected.items():
        actual[name] = hashlib.sha256((root / name).read_bytes()).hexdigest()
        if actual[name] != digest:
            raise ValueError(f'tokenizer SHA-256 mismatch: {name}')
    return ['--tokenizer', str(root)], str(root), actual
