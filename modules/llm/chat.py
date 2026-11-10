"""Tokenizer-backed chat rendering and prompt token counting."""


class ChatTemplate:
    tok = None
    thinking = False

    def render(self, messages: list[dict], tools: list[dict], add_generation_prompt: bool = True) -> str:
        kwargs = dict(tools=tools, add_generation_prompt=add_generation_prompt, tokenize=False)
        try:
            return self.tok.apply_chat_template(messages, enable_thinking=self.thinking, **kwargs)
        except TypeError:
            return self.tok.apply_chat_template(messages, **kwargs)

    def count_tokens(self, text: str) -> int:
        return len(self.tok(text, add_special_tokens=False)["input_ids"])
