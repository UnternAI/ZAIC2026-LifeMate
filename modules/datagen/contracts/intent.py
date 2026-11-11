from dataclasses import dataclass
from typing import Literal

from modules.datagen.sources.curriculum.policy import spoken_workflow_value


@dataclass(frozen=True)
class IntentLock:
    kind: Literal["stage", "missing", "ambiguous"]
    prefix: str
    cues: tuple[str, str]
    suffix: str
    target_slot: str | None = None

    def render(self, arm: int, ending: str = "") -> str:
        return " ".join(f"{self.prefix}{self.cues[arm]}{self.suffix} {ending}".split())

    def apply_writer(self, text: str) -> tuple[str, str]:
        observed = spoken_workflow_value(text.strip().rstrip(".!?"))
        for ending in POLITE_ENDINGS:
            if observed == spoken_workflow_value(self.render(0, ending)):
                return text, self.render(1, ending)
        raise ValueError("writer changed a locked intent cue or shared phrase")

    def matches(self, arm: int, hypotheses: list[str]) -> bool:
        allowed = {
            spoken_workflow_value(self.render(arm, ending)) for ending in POLITE_ENDINGS
        }
        return bool(hypotheses) and all(
            spoken_workflow_value(text) in allowed for text in hypotheses
        )
