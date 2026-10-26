import copy, json

SEP = "__"


def fn_name(tool_name):
    return tool_name.replace(".", SEP)


def tool_name(fn):
    return fn.replace(SEP, ".", 1)


def load_catalog(path):
    cat = json.load(open(path, encoding="utf-8"))
    return {t["name"]: t for a in cat["apps"] for t in a["tools"]}, {a["id"]: a for a in cat["apps"]}
