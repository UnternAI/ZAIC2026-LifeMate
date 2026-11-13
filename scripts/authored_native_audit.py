import argparse
import base64
import copy
import hashlib
import json
from pathlib import Path
import re
import shutil
import sqlite3
import tempfile
from collections import Counter
from dataclasses import dataclass

FORMAT = "native_clean_v1"
DATASET = "qualified_w2_clean_control_v1"

PROJECTIONS = ("full_evidence_v1", "native_semantic_v2")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def compact(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def decode(data):
    def pairs(items):
        out = {}
        for k, v in items:
            require(k not in out, "duplicate JSON key")
            out[k] = v
        return out
    return json.loads(data, object_pairs_hook=pairs, parse_constant=lambda _: require(False, "nonfinite JSON"))


@dataclass(frozen=True)
class Selection:
    case_id: str
    plan_id: str
    attempt_id: str
    track: str

    @classmethod
    def of(cls, value):
        require(all(isinstance(value.get(k), str) and value[k] for k in cls.__annotations__), "invalid typed selection")
        require(value["track"] == "text" and value["case_id"].startswith("lmgen-c2-"), "native clean selection requires c2/text")
        return cls(**{k: value[k] for k in cls.__annotations__})


class Reader:
    def __init__(self, frozen=None, evidence=None):
        self.frozen, self.evidence, self.data = frozen, evidence, {}


    def db(self, ref):
        data = self.ref(ref)

        with tempfile.TemporaryDirectory(prefix="native-audit-db-") as td:
            p = Path(td) / "db.sqlite"
            p.write_bytes(data)
            db = sqlite3.connect(p.as_uri() + "?mode=ro&immutable=1", uri=True)
            db.row_factory = sqlite3.Row
            require(db.execute("PRAGMA integrity_check").fetchone()[0] == "ok", "invalid frozen ledger")
            tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            result = {t: [dict(row) for row in db.execute('SELECT * FROM "' + t.replace('"', '""') + '"')] for t in tables}
            db.close()
        return result

    def stable(self):
        for path, data in list(self.data.items()):
            require(self.read(path) == data, "native source drift")


def unique(rows, key, label):
    out = {}
    for row in rows:
        k = row[key]
        require(k not in out, "duplicate/ambiguous " + label)
        out[k] = row
    return out


def jsonlines(reader, path):
    return [decode(line) for line in reader.read(path).splitlines() if line.strip()]


def validate_source(path, lineage_replay=None):
    reader = Reader()
    cases = validate_delivery(Path(path).resolve(), reader, lineage_replay)
    return {"cases": cases, "sources": reader.data}


def expand_content(value):
    def expand(v):
        if isinstance(v, dict):
            if set(v) == {"$audit_ref"}: return expand(value["content_pool"][v["$audit_ref"]])
            return {k: expand(x) for k, x in v.items()}
        if isinstance(v, list): return [expand(x) for x in v]
        return v
    return expand(value["case"])


def payloads(cases, projection="full_evidence_v1"):
    require(projection in PROJECTIONS, "unsupported native projection")
    result = {}
    for cid, case in cases.items():
        shown = semantic_projection(case) if projection == "native_semantic_v2" else case
        shared = intern_content(shown)
        expanded = expand_content(shared)
        require(expanded == shown, "lossless audit projection roundtrip failed")
        if projection == "native_semantic_v2":
            require(restore_semantic_projection(expanded, case) == case, "semantic projection restore failed")
        result[cid] = "### " + cid + " | native clean text\n" + compact(shared).decode() + "\n"
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("delivery", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--max-calls", type=int)
    parser.add_argument("--lineage-replay", type=Path)
    parser.add_argument("--projection", choices=PROJECTIONS, default="full_evidence_v1")
    cli = parser.parse_args()
    if cli.out:
        print(freeze(cli.delivery, cli.out, cli.max_calls, cli.lineage_replay, cli.projection))
    else:
        got = validate_source(cli.delivery, cli.lineage_replay)
        print(json.dumps({"valid": True, "cases": list(got["cases"]), "source_files": len(got["sources"])}))
