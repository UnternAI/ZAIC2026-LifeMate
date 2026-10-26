import argparse, importlib, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from .tools import load_catalog
from .agent import run_episode
from . import llm_client


def user_texts(item, mode, hyp):
    n_hist = sum(1 for h in item.get("history", []) if h["role"] == "user")
    keys = [f"{item['id']}:u{i}" for i in range(1, n_hist + 1)] + [f"{item['id']}:final"]
    if mode == "gold":
        texts = [h["audio_text"] for h in item["history"] if h["role"] == "user"] + [item["audio_text"]]
    else:
        texts = [hyp.get(k, "") for k in keys]
    return texts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--split", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--transcripts", default="gold"); ap.add_argument("--ids"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8); ap.add_argument("--no-reflect", action="store_true")
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    sys.path.insert(0, os.path.join(root, a.split))
    zt = importlib.import_module("zaic_tools")
    tools, apps = load_catalog(os.path.join(root, a.split, f"{a.split}_tools_catalog.json"))
    items = [json.loads(l) for l in open(os.path.join(root, a.split, f"{a.split}.jsonl"), encoding="utf-8") if l.strip()]
    if a.ids:
        keep = {l.strip() for l in open(a.ids, encoding="utf-8") if l.strip()}
        items = [it for it in items if it["id"] in keep]
    if a.limit:
        items = items[: a.limit]
    hyp = {}
    if a.transcripts != "gold":
        hyp = {h["utt"]: h["hyp"] for h in map(json.loads, open(a.transcripts, encoding="utf-8"))}
    os.makedirs(a.out, exist_ok=True)

    def one(item):
        env = zt.ToolEnv(a.split, item["id"], root=root)
        try:
            tr = run_episode(item, env, tools, apps, user_texts(item, a.transcripts, hyp), llm_client.chat, reflect=not a.no_reflect)
        except Exception as e:
            tr = {"error": repr(e)}
        return item["id"], env.get_tool_calls(), env.get_state_hash(), tr

    t0 = time.time()
    with ThreadPoolExecutor(a.threads) as ex:
        res = list(ex.map(one, items))
    with open(os.path.join(a.out, "submission.jsonl"), "w", encoding="utf-8", newline="\n") as fs, \
         open(os.path.join(a.out, "traces.jsonl"), "w", encoding="utf-8", newline="\n") as ft:
        for sid, calls, h, tr in res:
            fs.write(json.dumps({"id": sid, "tool_calls": calls, "state_hash": h}, ensure_ascii=False) + "\n")
            ft.write(json.dumps({"id": sid, **tr}, ensure_ascii=False, default=str) + "\n")
    errs = sum(1 for r in res if "error" in r[3])
    el = [r[3].get("elapsed_s", 0) for r in res if "elapsed_s" in r[3]]
    el.sort()
    print(json.dumps({"n": len(res), "errors": errs, "wall_s": round(time.time() - t0, 1),
                      "episode_s_p50": el[len(el) // 2] if el else None, "episode_s_p95": el[int(0.95 * len(el))] if el else None}))


if __name__ == "__main__":
    main()
