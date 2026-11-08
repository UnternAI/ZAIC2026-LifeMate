import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lifemate.agent import Agent, AgentConfig
from lifemate.asr import load_cache
from lifemate.data import load_catalog, load_split
from lifemate.llm import TokenizerOnly
from lifemate.speech_verify import SPEECH_SPEC, SPEECH_TOOL

TR = re.compile(r"<tool_response>\n(.*?)\n</tool_response>", re.S)


class GoldEnv:
    def __init__(self, item):
        self.res, self.calls = item["label"]["tool_results"], []

    def validate(self, name, args):
        return {"ok": True}


    def get_tool_calls(self):
        return self.calls


def main():
    sft = {r["id"]: r for r in map(json.loads, open(sys.argv[1], encoding="utf-8"))}
    root, asr = Path(sys.argv[2]), load_cache(Path(sys.argv[3]))
    limit = int(sys.argv[4]) if len(sys.argv) > 4 else 10 ** 9
    items = [x for x in load_split(root, "train") if x["id"] in sft][:limit]
    cat = load_catalog(root, "train")
    cat[SPEECH_TOOL] = SPEECH_SPEC
    st = Counter()

    class Replay(TokenizerOnly):
        ...

    def verifier(ep, args):
        segs = sft[ep.item["id"]]["segments"]
        for i, (t, l) in enumerate(segs):
            if l and f"<function={SPEECH_TOOL}>" in t:
                return json.loads(TR.search(segs[i + 1][0]).group(1))
        return {"ok": False}

    llm = Replay("unsloth/Qwen3.5-4B", thinking=True)
    agent = Agent(llm, cat, AgentConfig(fewshot_k=0, speech_tool=True, keep_reasoning=True, max_rounds=30, max_calls=30),
                  None, exclude_self=True, verifier=verifier)
    eps = []
    for x in items:
        texts = {p: asr.get(p, t) for p, t in [(x["audio"], x["audio_text"])] +
                 [(h["audio"], h["audio_text"]) for h in x["history"] if h["role"] == "user"]}
        eps.append(agent.start(x, GoldEnv(x), texts))
    agent.run(eps, batch_size=512, log_every=0)
    ok = sum(ep.env.get_tool_calls() == [{"name": c["name"], "arguments": c["arguments"]} for c in ep.item["label"]["tool_calls"]]
             for ep in eps)
    st.pop("in", None)
    print(json.dumps({**st, "call_khop_nhan": f"{ok}/{len(eps)}", "loi": sum(e.error is not None for e in eps)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
