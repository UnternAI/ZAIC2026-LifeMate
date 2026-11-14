import json, os, re, time, urllib.error, urllib.request
from pathlib import Path
from types import SimpleNamespace

SETS = Path(".")
MODEL = os.environ.get("QWEN_REVIEW_MODEL", "qwen4-max-preview")


_rules = os.environ.get("AUTHORED_REVIEW_RULES")


def catalog(pack: Path) -> str:
    out = []
    for f in sorted((pack / "apps").glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        app = d.get("app_id") or d.get("id") or f.stem
        out.append(f"## app {app}: {d.get('name_vi') or d.get('display_name') or d.get('name') or ''} - {str(d.get('description') or '')[:200]}")
        for t in d.get("tools", []):
            ps = []
            params = t.get("parameters") or t.get("params") or {}
            props = params.get("properties", params) if isinstance(params, dict) else params
            req = set(params.get("required", [])) if isinstance(params, dict) else set()
            if isinstance(props, dict):
                for k, v in props.items():
                    v = v if isinstance(v, dict) else {}
                    enum = v.get("enum")
                    ps.append(f"{k}{'*' if k in req or v.get('required') else ''}:{v.get('type', '')}" + (f" in {enum}" if enum else "") + (f" ({str(v.get('description'))[:80]})" if v.get("description") else ""))
            elif isinstance(props, list):
                for v in props:
                    ps.append(f"{v.get('name')}{'*' if v.get('required') else ''}:{v.get('type', '')}" + (f" in {v.get('enum')}" if v.get("enum") else "") + (f" ({str(v.get('description'))[:80]})" if v.get("description") else ""))
            out.append(f"- {app}.{t.get('name')} [{t.get('kind') or t.get('effect') or ''}]: {str(t.get('description') or '')[:160]} | " + "; ".join(ps))
    return "\n".join(out)


def clip(o, n=1400):
    s = json.dumps(o, ensure_ascii=False)
    return s if len(s) <= n else s[:n] + f" ...[{len(s) - n} more characters]"


def as_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(m.group(0)) if m else {"_unparsed": text[:500]}
    except ValueError:
        return {"_unparsed": text[:500]}


def blind_input(m: dict) -> str:
    head = f"CURRENT TIME: {m['now']}\nUSER CONTEXT: {clip(m['context'], 600)}\n"
    hist = "".join(f"EARLIER TURN: {t}\n" for t in m["history_texts"])
    return f"INSTALLED APPS AND TOOLS\n{catalog(m['pack'])}\n\n{head}{hist}REQUEST: {m['request']}"
