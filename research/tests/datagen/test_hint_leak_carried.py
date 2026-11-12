import modules.datagen.checks.thinking.hint_leak as HL
from modules.datagen.agents.prompts.rules import THINKING_HINTS_V8


def test_closing_sentences_stay_in_known_hints():
    assert set(HL.CLOSING_SENTENCES) <= set(HL.known_hints())


def test_a_hint_the_request_never_carried_cannot_leak():
    other = THINKING_HINTS_V8[-1]
    words = " ".join(other.split()[:40])
    assert HL.check_hint_leak(words, "").status.value == "fail"
    carried = (THINKING_HINTS_V8[0],) + HL.CLOSING_SENTENCES
    if not set(HL.hint_ngrams((other,))) & set(HL.hint_ngrams(carried)):
        assert HL.check_hint_leak(words, "", hints=carried).status.value == "pass"
