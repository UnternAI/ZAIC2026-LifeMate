from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import plistlib
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from authored_audit_chunks import ID_HEAD, PRODUCERS, PROTOCOL, speech_lines, tool_lines


class QualificationError(ValueError):
    ...


def require(condition, message):
    if not condition:
        raise QualificationError(message)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def unique_object(pairs):
    out = {}
    for key, value in pairs:
        require(key not in out, f"duplicate JSON key: {key}")
        out[key] = value
    return out


def decode(data, label):
    try:
        return json.loads(data, object_pairs_hook=unique_object)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise QualificationError(f"{label}: invalid JSON: {error}") from error


def compact(doc):
    return json.dumps(doc, ensure_ascii=False, separators=(",", ":"))


class Evidence:

    def read(self, path):
        path = Path(path).resolve()
        try:
            data = path.read_bytes()
        except OSError as error:
            raise QualificationError(f"{path}: missing/unreadable evidence: {error}") from error
        digest = sha256(data)
        if path in self.hashes:
            require(self.hashes[path] == digest, f"{path}: evidence changed during qualification")
        self.hashes[path] = digest
        return data

    def json(self, path):
        return decode(self.read(path), path)

    def stable(self):
        for path, digest in self.hashes.items():
            try:
                require(sha256(path.read_bytes()) == digest, f"{path}: evidence changed during qualification")
            except OSError as error:
                raise QualificationError(f"{path}: evidence disappeared during qualification") from error


def validate_verdicts(result, ids, label):
    require(isinstance(result, dict) and set(result) == {"verdicts"} and isinstance(result["verdicts"], list), f"{label}: invalid verdict envelope")
    found = {}
    for row in result["verdicts"]:
        require(isinstance(row, dict) and set(row) == {"id", "verdict", "category", "reason"}, f"{label}: invalid verdict shape")
        cid = row["id"]
        require(isinstance(cid, str) and cid in ids and cid not in found, f"{label}: unknown/duplicate case id {cid}")
        require(row["verdict"] in VERDICTS and row["category"] in CATEGORIES and isinstance(row["reason"], str), f"{label}: invalid verdict fields")
        require(row["verdict"] != "ok" or (row["category"] == "none" and row["reason"] == ""), f"{label}: ok has a fault category/reason")
        found[cid] = row
    return found


def validate_ruling(result, label):
    require(isinstance(result, dict) and set(result) == {"upheld", "evidence"} and type(result["upheld"]) is bool and isinstance(result["evidence"], str) and result["evidence"].strip(), f"{label}: invalid adjudication")
    return result


def exact_rows(rows, expected, label):
    require(isinstance(rows, list), f"{label}: no results list")
    got = {}
    for row in rows:
        require(isinstance(row, dict) and isinstance(row.get("id"), str), f"{label}: invalid case row")
        require(row["id"] not in got, f"{label}: duplicate case {row['id']}")
        got[row["id"]] = row
    require(set(got) == set(expected), f"{label}: missing/unknown final case coverage")
    for cid, want in expected.items():
        require(got[cid] == want, f"{label}: {cid}: final differs from independently recomputed verdict/evidence/binding")


def full_protocol_identity(protocol_bytes, evidence):

    producers = {name: sha256(evidence.read(Path(__file__).with_name(name))) for name in PRODUCERS}
    return json.dumps({"schema": "authored-audit-full-input-v2", "producers": producers,
                       "workflow": sha256(protocol_bytes)}, sort_keys=True).encode()


if __name__ == "__main__":
    raise SystemExit(main())
