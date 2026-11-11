from __future__ import annotations

import collections
from pathlib import Path

from modules.agent.v75 import V75Agent
from modules.agent.v75 import V75Config

from modules.datagen.sources.train_steps import _Renderer
from modules.datagen.sources.train_steps import iter_call_steps

GEN_OPEN = "<|im_start|>assistant\n<think>\n"


def load_template(tokenizer: str):
    import os

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(tokenizer)


def _render(
    tok, messages: list[dict], tools: list[dict], add_generation_prompt: bool
) -> str:
    return tok.apply_chat_template(
        messages,
        tools=tools,
        add_generation_prompt=add_generation_prompt,
        tokenize=False,
        enable_thinking=True,
    )


def sft_agent() -> V75Agent:

    agent = V75Agent(
        V75Config(asr_post=(), speech_placebo=True),
        llm=_Renderer(),
        transcriber=lambda s: {},
    )
    agent.setup("train")
    return agent


def step_messages(
    wanted: set[tuple[str, str, int]],
    asr_cache: str | None,
    holdout: Path,
    stats: collections.Counter,
) -> dict[tuple[str, str, int], tuple[list, list, dict]]:

    out = {}
    for x, inp, i, c, msgs, tools in iter_call_steps(
        sft_agent(), asr_cache, holdout, None, stats
    ):
        k = (x["id"], inp, i)
        if k in wanted:
            out[k] = ([dict(m) for m in msgs], tools, c)
    return out


def all_step_messages(
    wanted: set[tuple[str, str, int]],
    asr_cache: str,
    holdout: Path,
    stats: collections.Counter,
) -> dict[tuple[str, str, int], tuple[list, list, dict | None]]:

    from modules.datagen.sources.sft_all_steps import iter_train_steps

    out = {}
    for x, inp, i, c, msgs, tools in iter_train_steps(
        asr_cache, holdout, stats, agent=sft_agent()
    ):
        k = (x["id"], inp, i)
        if k in wanted:
            out[k] = ([dict(m) for m in msgs], tools, c)
    return out


def render_row(
    tok,
    messages: list[dict],
    tools: list[dict],
    call: dict | None,
    reasoning: str,
    answer: str = "",
) -> list[list]:

    prompt = _render(tok, messages, tools, True)
    if not prompt.endswith(GEN_OPEN):
        raise ValueError("chat template did not open a thinking turn")
    turn = {
        "role": "assistant",
        "content": "" if call else answer.strip(),
        "reasoning_content": reasoning.strip(),
    }
    if call:
        turn["tool_calls"] = [
            {
                "type": "function",
                "function": {"name": call["name"], "arguments": call["arguments"]},
            }
        ]
    full = _render(tok, messages + [turn], tools, False)
    if not full.startswith(prompt[: -len(GEN_OPEN)]):
        raise ValueError("assistant turn does not extend the prompt")
    completion = full[len(prompt[: -len(GEN_OPEN)]) :]
    head = GEN_OPEN + reasoning.strip()
    if not completion.startswith(head):
        raise ValueError("assistant turn does not start with the reasoning")
    completion = completion[len(GEN_OPEN) :].rstrip("\n")
    return [[prompt, 0], [completion, 1]]
