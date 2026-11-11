import asyncio
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


from modules.asr.evaluation.challenges import (
    AuthoredChallenge, BlindVerification, LocalQwenClient, author_request, blind_request,
    candidate_coverage, check_author, check_verification, generate, local_url,
    planned_groups, read_patterns, selector_input,
)
from modules.asr.evaluation.confusions import CATEGORIES


def response(payload, *, finish='stop', model='base'):
    content = payload if isinstance(payload, str) else json.dumps(payload)
    return dict(model=model, choices=[dict(finish_reason=finish, message=dict(content=content))])


class ChallengeContractsTests(unittest.TestCase):
    def test_abstract_counts_allocate_five_supported_groups_not_zero_support(self):
        counts = dict(zip(CATEGORIES, [2, 10, 0, 5, 57, 18]))
        groups = planned_groups(counts, 24)
        self.assertEqual(len(groups), 24)
        self.assertEqual(len(set(groups)), 5)
        self.assertNotIn('assistant_context_entities', groups)
        self.assertEqual(groups, planned_groups(counts, 24))


class LocalModelTests(unittest.IsolatedAsyncioTestCase):


    async def test_ambiguous_verdict_remains_rejected(self):
        ambiguous = verdict()
        ambiguous['status'] = 'ambiguous'
        summary, attempt, calls = await self.run_fixture([response(authored()), response(ambiguous)])
        self.assertEqual(summary['rejected'], 1)
        self.assertEqual(summary['verified'], 0)
        self.assertEqual(attempt['verification']['status'], 'ambiguous')


if __name__ == '__main__':
    unittest.main()
