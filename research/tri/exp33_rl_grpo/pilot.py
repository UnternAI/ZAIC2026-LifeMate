import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path


HERE = Path(__file__).resolve().parent
TRI = HERE.parent


BASE = "unsloth/Qwen3.5-4B"


class Learner:

    def logp(self, ctx_text: str, ids: list[int]):
        torch = self.torch
        ctx = self.tok(ctx_text, add_special_tokens=False)["input_ids"]
        out = self.model(input_ids=torch.tensor([ctx + ids], device="cuda"), logits_to_keep=len(ids) + 1)
        logits = out.logits[0, -(len(ids) + 1):-1].float()
        return torch.log_softmax(logits, -1).gather(1, torch.tensor(ids, device="cuda")[:, None])[:, 0], len(ctx) + len(ids)


def think_len(rows) -> float:

    xs = []
    for r in rows:
        for rnd in r["rounds"]:
            raw = rnd["pieces"][0]["text"]
            xs.append(len(raw.split("</think>", 1)[0]))
    return round(sum(xs) / max(len(xs), 1), 1)
