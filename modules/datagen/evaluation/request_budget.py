from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
from dataclasses import replace
import hashlib


class RenderEnvelopeOverflow(ValueError):


    def __init__(self, logical_key: str, input_tokens: int, total_limit: int):
        self.logical_key = logical_key
        self.input_tokens = input_tokens
        self.total_limit = total_limit
        super().__init__(
            f"rendering envelope exhausted for {logical_key}: {input_tokens} >= {total_limit}"
        )


@dataclass
class RenderEnvelope:


    renderer: object
    total_limit: int = 16384
    rows: list[dict] = field(default_factory=list, init=False)

    def __post_init__(self):
        if type(self.total_limit) is not int or self.total_limit <= 0:
            raise ValueError("rendering envelope limit must be a positive integer")

    def __call__(self, request):
        if type(request.max_tokens) is not int or request.max_tokens <= 0:
            raise ValueError("request output budget must be a positive integer")
        rendered = self.renderer.render(
            list(request.messages), list(request.tools or ())
        )
        count = self.renderer.count_tokens(rendered)
        if type(count) is not int or count < 0:
            raise ValueError("renderer must return a nonnegative integer token count")
        selected = min(request.max_tokens, max(0, self.total_limit - count))
        self.rows.append(
            {
                "logical_key": request.logical_key,
                "role": request.role,
                "scope": "configured_rendering_envelope",
                "rendered_sha256": hashlib.sha256(rendered.encode()).hexdigest(),
                "input_tokens": count,
                "original_output_tokens": request.max_tokens,
                "selected_output_tokens": selected,
                "total_limit": self.total_limit,
                "bounded": selected != request.max_tokens,
            }
        )
        if selected <= 0:
            raise RenderEnvelopeOverflow(request.logical_key, count, self.total_limit)
        return (
            replace(request, max_tokens=selected)
            if selected != request.max_tokens
            else request
        )
