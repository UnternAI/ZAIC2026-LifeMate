import argparse
import collections
import json
import re
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--data", type=Path, required=True)
ap.add_argument("--holdout", type=Path)
ap.add_argument("--out", type=Path)
a = ap.parse_args()

CALL = re.compile(r"<function=([^>\n]+)>")


USER = re.compile(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", re.S)


def rows(p):
    for l in open(p, encoding="utf-8"):
        r = json.loads(l)
        pre = r["segments"][0][0]
        k = (r["id"], pre.count("<|im_start|>assistant") - 1)
        yield k, r, l


def parts(r):

    segs = r["segments"]
    last = segs[-1][0]
    th, sep, act = last.partition("</think>")
    if len(segs) == 2 and sep:
        return th.strip(), act
    return None, (act if sep else last)


def beh(act):
    names = [n.strip() for n in CALL.findall(act)]
    if not names:
        return "final"
    return "ask" if "sys.ask_missing_info" in names else "call"


def summ(rs):
    c = collections.Counter(beh(parts(r)[1]) for r in rs)
    th = [parts(r)[0] for r in rs]
    has = [t for t in th if t]
    n = max(1, len(rs))
    ask_t = sum(bool(ASK_WORDS.search(t)) for t in has)
    return {"n": len(rs), **{b: f"{c[b]} ({100 * c[b] / n:.1f}%)" for b in ("call", "ask", "final")},
            "co_thinking": len(has), "thinking_tb": round(sum(map(len, has)) / max(1, len(has))),
            "thinking_nhac_hoi": f"{ask_t} ({100 * ask_t / max(1, len(has)):.1f}%)"}


V = {}

d_txt_lines = collections.Counter(l for k, r, l in V["v5d"] if NOTE not in r["segments"][0][0].split("<|im_end|>", 1)[0])
d_asr = {k: r for k, r, l in V["v5d"] if NOTE in r["segments"][0][0].split("<|im_end|>", 1)[0]}
left = collections.Counter(d_txt_lines)
b_asr, b_txt = {}, {}
for k, r, l in V["v5b"]:
    if left[l] > 0:
        left[l] -= 1
        b_txt[k] = r
    else:
        assert k not in b_asr
        b_asr[k] = r
d_txt = {k: r for k, r, l in V["v5d"] if NOTE not in r["segments"][0][0].split("<|im_end|>", 1)[0]}

common = sorted(set(b_asr) & set(d_asr))
only_d = sorted(set(d_asr) - set(b_asr))
only_b = sorted(set(b_asr) - set(d_asr))
same_act = sum(parts(b_asr[k])[1] == parts(d_asr[k])[1] for k in common)
chg = [k for k in common if parts(b_asr[k])[0] != parts(d_asr[k])[0]]

txt_pre = {k: r["segments"][0][0] for k, r in b_txt.items()}


R["chi_v5d_co_text_cung_buoc"] = sum(k in d_txt for k in only_d)
R["chi_v5d_cung_action_voi_text"] = sum(k in d_txt and parts(d_txt[k])[1] == parts(d_asr[k])[1] for k in only_d)
R["chi_v5d_cung_thinking_voi_text"] = sum(k in d_txt and parts(d_txt[k])[0] == parts(d_asr[k])[0] for k in only_d)


fmt = collections.Counter()

R["dinh_dang_khoi_v5d"] = {"hang": len(d_asr), **fmt}
if a.holdout:
    hold = {l.strip() for l in open(a.holdout, encoding="utf-8") if l.strip()}
    R["hang_holdout"] = {n: sum(k[0] in hold for k, _, _ in V[n]) for n in V}
print(json.dumps(R, ensure_ascii=False, indent=1))
if a.out:
    a.out.write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
