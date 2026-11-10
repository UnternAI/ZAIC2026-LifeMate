import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import zipfile

from .audio import safe_path


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def install(bundle, root, manifest):
    bundle, root = Path(bundle), Path(root)
    if any(p.lower().endswith("_environment") for p in bundle.resolve().parts):
        raise ValueError("Environment paths are forbidden")
    if sha256(bundle) != manifest["bundle_sha256"]:
        raise ValueError("Handoff ZIP checksum mismatch")
    destinations = [(entry, safe_path(root, entry["path"])) for entry in manifest["files"]]
    for entry, dst in destinations:
        if dst.exists() and (not dst.is_file() or sha256(dst) != entry["sha256"]):
            raise ValueError(f"Different local file preserved: {dst}")
    with zipfile.ZipFile(bundle) as z:
        for entry, dst in destinations:
            if dst.exists():
                continue
            member = manifest["bundle_prefix"] + entry["path"]
            if z.getinfo(member).file_size != entry["bytes"]:
                raise ValueError(f"Size mismatch: {member}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = None
            try:
                with tempfile.NamedTemporaryFile(dir=dst.parent, prefix=dst.name+".", suffix=".tmp", delete=False) as f:
                    tmp = Path(f.name)
                    with z.open(member) as source:
                        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
                            f.write(chunk)
                if sha256(tmp) != entry["sha256"]:
                    raise ValueError(f"File checksum mismatch: {member}")
                tmp.replace(dst)
            finally:
                if tmp is not None:
                    tmp.unlink(missing_ok=True)
    return verify(root, manifest)


def verify(root, manifest):
    for entry in manifest["files"]:
        p = safe_path(root, entry["path"])
        if p.stat().st_size != entry["bytes"] or sha256(p) != entry["sha256"]:
            raise ValueError(f"Weight/config checksum mismatch: {p}")
    return dict(verified_files=len(manifest["files"]), bundle_sha256=manifest["bundle_sha256"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("weights"))
    ap.add_argument("--bundle", type=Path, help="Install only pinned weights; omit to verify existing files")
    a = ap.parse_args()
    manifest = json.loads(Path(__file__).with_name("WEIGHTS.json").read_text())
    result = install(a.bundle, a.root, manifest) if a.bundle else verify(a.root, manifest)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
