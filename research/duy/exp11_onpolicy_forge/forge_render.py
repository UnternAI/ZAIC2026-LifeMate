from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def load_tokenizer(path: Path = LORA_TOK):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(path))


def render_prompt(tok, messages: list[dict], tools: list[dict]) -> str:
    return tok.apply_chat_template(messages, tools=tools, add_generation_prompt=True, tokenize=False, enable_thinking=True)


def render_target(tok, messages: list[dict], tools: list[dict], content: str, calls, reasoning: str | None) -> str:

    prompt = render_prompt(tok, messages, tools)
    full = tok.apply_chat_template(messages + [assistant_message(content, calls, reasoning or "")], tools=tools,
                                   add_generation_prompt=False, tokenize=False, enable_thinking=True)
    if not full.startswith(prompt[: -len("<think>\n")]):
        raise ValueError("chat template does not extend the prompt")
    tail = full[len(prompt) - len("<think>\n"):]
    if not tail.startswith("<think>\n"):
        raise ValueError(f"unexpected assistant start: {tail[:40]!r}")
    return tail[len("<think>\n"):].rstrip("\n")


def make_row(tok, sid: str, messages, tools, content: str, calls, reasoning: str | None, **meta) -> dict:
    prompt = render_prompt(tok, messages, tools)
    target = render_target(tok, messages, tools, content, calls, reasoning)
    if reasoning:
        segs = [[prompt, 0], [target, 1]]
    else:
        head, sep, act = target.partition("</think>")
        if head.strip() or not sep:
            raise ValueError("empty reasoning should render as '\\n</think>'")
        segs = [[prompt, 0], [head + sep, 0], [act, 1]]
    return {"id": sid, "segments": segs, **({"meta": meta} if meta else {})}
