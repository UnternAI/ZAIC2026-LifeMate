from dataclasses import dataclass
import hashlib


@dataclass
class PromptFootprints:
    renderer: object
    context_limit: int = 16384

    def __post_init__(self):
        self.rows = []

    def __call__(self, request):
        rendered = self.renderer.render(
            list(request.messages), list(request.tools or ())
        )
        tokens = self.renderer.count_tokens(rendered)
        self.rows.append(
            {
                "logical_key": request.logical_key,
                "rendered_sha256": hashlib.sha256(rendered.encode()).hexdigest(),
                "input_tokens": tokens,
                "reserved_output_tokens": request.max_tokens,
                "within_reserved_context": tokens + request.max_tokens
                <= self.context_limit,
            }
        )
