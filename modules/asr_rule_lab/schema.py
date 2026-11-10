import hashlib
import json
import math
import unicodedata


class LabError(ValueError):
    ...


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def strict_json(raw, limit=65536):
    if not isinstance(raw, (str, bytes)) or len(raw.encode("utf-8") if isinstance(raw, str) else raw) > limit:
        raise LabError("JSON byte bound exceeded")
    def pairs(items):
        out = {}
        for key, value in items:
            if key in out:
                raise LabError("duplicate JSON key")
            out[key] = value
        return out
    try:
        value = json.loads(raw, object_pairs_hook=pairs,
                           parse_constant=lambda _: (_ for _ in ()).throw(LabError("nonfinite JSON")))
        canonical(value)
        return value
    except (ValueError, UnicodeError, TypeError, RecursionError) as exc:
        raise LabError("invalid JSON") from exc


def keys(value, required, optional=()):
    if type(value) is not dict or set(value) - set(required) - set(optional) or set(required) - set(value):
        raise LabError("invalid object fields")


def text(value, bound=512):
    if type(value) is not str or not value or len(value) > bound or any(ord(c) < 32 for c in value):
        raise LabError("invalid bounded string")
    return value


def validate_rule(rule):
    keys(rule, ("id", "version", "source", "license", "group", "apply_when", "abstain_when", "operation"))
    for key in ("id", "source", "license", "group", "apply_when", "abstain_when"):
        text(rule[key])
    if type(rule["version"]) is not int or not 1 <= rule["version"] <= 10000:
        raise LabError("invalid rule version")
    op = rule["operation"]
    if type(op) is not dict:
        raise LabError("invalid operation")
    if op.get("kind") == "nfc":
        keys(op, ("kind",))
        if rule["apply_when"] != NFC_APPLY or rule["abstain_when"] != NFC_ABSTAIN:
            raise LabError("NFC scope must match the fixed protected-token scope")
    elif op.get("kind") == "literal":
        keys(op, ("kind", "before", "after"))
        text(op["before"], 128)
        text(op["after"], 128)
        if not op["before"].isalpha() or not op["after"].isalpha():
            raise LabError("literal edits require atomic alphabetic tokens; protected spans cannot be rewritten")
        if not op["before"].islower() or not op["after"].islower():
            raise LabError("literal edits cannot consume or create uppercase codes")
        if rule["apply_when"] != LITERAL_APPLY or rule["abstain_when"] != LITERAL_ABSTAIN:
            raise LabError("literal scope must match the fixed enforceable scope")
        if op["before"] == op["after"] or op["before"] in op["after"]:
            raise LabError("non-idempotent or empty literal rule")
    else:
        raise LabError("operation is not in allowlist")
    return strict_json(canonical(rule))


def apply_rule(rule, value):
    rule = validate_rule(rule)
    text(value, 2048)
    op = rule["operation"]
    if op["kind"] == "nfc":


        chunks, start = [], 0
        for index, char in enumerate(value + " "):
            if char.isspace():
                if start < index:
                    token = value[start:index]
                    normalized = unicodedata.normalize("NFC", token)
                    chunks.append(normalized if normalized.isalpha() and normalized.islower() else token)
                if index < len(value):
                    chunks.append(char)
                start = index + 1
        result = "".join(chunks)
    else:


        before, after = op["before"], op["after"]
        chunks, cursor = [], 0
        while True:
            pos = value.find(before, cursor)
            if pos < 0:
                chunks.append(value[cursor:])
                break
            end = pos + len(before)
            matched = (pos == 0 or value[pos - 1].isspace()) and (end == len(value) or value[end].isspace())
            chunks.extend((value[cursor:pos], after if matched else before))
            cursor = end
        result = "".join(chunks)
    if len(result) > 2048:
        raise LabError("output bound exceeded")
    return result


def validate_splits(dev, sealed, split):
    keys(split, ("term_disjoint", "group_disjoint"))
    if any(type(v) is not bool for v in split.values()):
        raise LabError("split declarations must be boolean")
    for cases in (dev, sealed):
        if type(cases) is not list or not 1 <= len(cases) <= 1000:
            raise LabError("empty or oversized trusted split")
        for case in cases:
            keys(case, ("id", "source", "lineage", "term", "group", "input", "gold", "target"))
            for key in ("id", "source", "lineage", "term", "group"):
                text(case[key], 128)
            text(case["input"], 2048)
            text(case["gold"], 2048)
            if type(case["target"]) is not bool:
                raise LabError("target must be boolean")
            if case["target"] != (case["input"] != case["gold"]):
                raise LabError("target label disagrees with gold")
        if len({c["id"] for c in cases}) != len(cases):
            raise LabError("duplicate case id")
    for field in ("id", "source", "lineage", "term", "group"):
        if field in ("term", "group") and not split[field + "_disjoint"]:
            continue
        if {c[field] for c in dev} & {c[field] for c in sealed}:
            raise LabError("dev/sealed overlap: " + field)
