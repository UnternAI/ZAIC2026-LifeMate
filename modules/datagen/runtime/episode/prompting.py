from __future__ import annotations

from dataclasses import dataclass
import hashlib
from copy import deepcopy

from modules.datagen.contracts.core import canonical_hash
from modules.datagen.contracts.episodes.work import RoundCapture
from modules.datagen.runtime.episode.adapter import HarnessAgent, PromptOverflow


@dataclass(frozen=True)
class StaticInventedGuidance:
    text: str
    source_hashes: tuple[str, ...]
    case_ids: tuple[str, ...] = ()
    families: tuple[str, ...] = ()
    lineages: tuple[str, ...] = ()


    def digest(self):
        return canonical_hash(
            {
                "text": self.text,
                "sources": self.source_hashes,
                "case_ids": self.case_ids,
                "families": self.families,
                "lineages": self.lineages,
            }
        )


class CandidateGuidedHarnessAgent(HarnessAgent):


    def __init__(self, *args, guidance: StaticInventedGuidance, **kwargs):
        if type(guidance) is not StaticInventedGuidance:
            raise ValueError("qualified static invented guidance required")
        super().__init__(*args, **kwargs)
        self.guidance = guidance

    def capture(self, handle):
        original = super().capture(handle)
        messages = deepcopy(original.messages)
        if (
            not messages
            or messages[0]["role"] != "system"
            or not isinstance(messages[0].get("content"), str)
        ):
            raise ValueError("maintained system message required for static guidance")
        messages[0]["content"] += "\n\n" + self.guidance.text
        prompt = self.llm.render(messages, original.tools)
        if (
            self.llm.count_tokens(prompt)
            + self.spec.think_budget
            + self.spec.action_budget
            > 16384
        ):
            raise PromptOverflow(
                "actual candidate prompt exceeds joint 16384-token budget"
            )
        return RoundCapture(
            round=original.round,
            messages=messages,
            tools=deepcopy(original.tools),
            prompt_sha1=hashlib.sha1(prompt.encode()).hexdigest(),
        )
