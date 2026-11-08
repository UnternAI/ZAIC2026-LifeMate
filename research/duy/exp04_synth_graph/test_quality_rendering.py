from __future__ import annotations

import copy
import hashlib
import importlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def hashes(path):
    return {name: hashlib.sha256((path / name).read_bytes()).hexdigest() for name in FILES}


def oracle_prompt(tok, rows, index, tools=None):

    prefix = copy.deepcopy(rows[:index])
    for row in prefix:
        row.pop("reasoning", None)
        row.pop("reasoning_content", None)
        for call in row.get("tool_calls") or []:
            args = call["function"].get("arguments", {})
            call["function"]["arguments"] = json.loads(args) if isinstance(args, str) else args
    text = tok.apply_chat_template(prefix, tools=tools or [], tokenize=False, add_generation_prompt=True, enable_thinking=True)
    return tok(text, add_special_tokens=False)["input_ids"]


class RenderingTests(unittest.TestCase):

    def render(self, rows, **kwargs):
        index = len(rows) - 1
        oracle = kwargs.pop("oracle_tokens", oracle_prompt(self.tok, rows, index))
        return self.renderer.render_target(rows, [], index, oracle, **kwargs)


    def test_missing_empty_and_conflicting_reasoning_reject(self):
        for value in (None, "", "   "):
            rows = messages(value)
            result = self.render(rows)
            self.assertFalse(result["passed"])
            self.assertIn("missing_reasoning", result["reasons"])
        rows = messages("x")
        rows[-1]["reasoning_content"] = "different"
        result = self.render(rows)
        self.assertIn("conflicting_reasoning", result["reasons"])
        rows[-1].pop("reasoning")
        self.assertTrue(self.render(rows)["passed"])


    def test_missing_or_mismatched_oracle_never_passes(self):
        for oracle, reason in ((None, "oracle_missing"), ([], "oracle_missing"), ([99], "oracle_mismatch")):
            result = self.render(messages(), oracle_tokens=oracle)
            self.assertFalse(result["passed"])
            self.assertIn(reason, result["reasons"])
            self.assertEqual(result["segments"], [])
            self.assertEqual(result["input_ids"], [])
            self.assertEqual(result["labels"], [])

    def test_training_and_context_limits_are_inclusive_and_fail_closed(self):
        accepted = self.render(messages())
        n_train, n_prompt = accepted["n_tokens"], len(accepted["prompt_ids"])
        self.assertTrue(self.render(messages(), max_sequence_tokens=n_train, max_context_tokens=n_prompt + 2048)["passed"])
        for kwargs, reason in (({"max_sequence_tokens": n_train - 1}, "sequence_too_long"),
                               ({"max_context_tokens": n_prompt + 2047}, "context_too_long")):
            result = self.render(messages(), **kwargs)
            self.assertFalse(result["passed"])
            self.assertIn(reason, result["reasons"])
            self.assertEqual(result["segments"], [])

    def test_segment_tokenization_accounts_for_boundary_merge(self):
        with tempfile.TemporaryDirectory() as root:
            path, expected, tok = fixture_snapshot(Path(root), merge_boundary=True)
            renderer = self.renderer_class(path, REVISION, expected)
            rows = messages()
            result = renderer.render_target(rows, [], 1, oracle_prompt(tok, rows, 1))
            self.assertTrue(result["passed"], result)
            whole = tok("".join(x[0] for x in result["segments"]), add_special_tokens=False)["input_ids"]
            self.assertNotEqual(result["input_ids"], whole)
            independently = [token for text, _ in result["segments"] for token in tok(text, add_special_tokens=False)["input_ids"]]
            self.assertEqual(result["input_ids"], independently)


    def test_caller_cannot_raise_hard_policy_ceilings(self):
        for kwargs in ({"max_reasoning_tokens": 513}, {"max_sequence_tokens": 12289},
                       {"max_context_tokens": 16385}, {"max_new_tokens": 16385}):
            result = self.render(messages(), **kwargs)
            self.assertFalse(result["passed"], (kwargs, result))
            self.assertIn("invalid_limits", result["reasons"])
            self.assertEqual(result["segments"], [])

    def test_generated_target_must_fit_generation_budget(self):
        n_generated = self.render(messages())["n_loss"]
        self.assertTrue(self.render(messages(), max_new_tokens=n_generated)["passed"])
        rejected = self.render(messages(), max_new_tokens=n_generated - 1)
        self.assertFalse(rejected["passed"], rejected)
        self.assertIn("generation_too_long", rejected["reasons"])
        self.assertEqual(rejected["labels"], [])


class ActualPinnedTokenizerTests(unittest.TestCase):
    ...


if __name__ == "__main__":
    unittest.main()
