import asyncio
import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch


from modules.asr.evaluation.challenges import (
    AuthoredChallenge, BlindVerification, LocalQwenClient, author_request, blind_request,
    candidate_coverage, check_author, check_verification, generate, local_url,
    digest, planned_groups, prompt_profile_spec, read_patterns, selector_input,
)
from modules.asr.evaluation.confusions import CATEGORIES
from modules.asr.evaluation import model_identity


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


class ModelIdentityTests(unittest.TestCase):


    def test_receipt_command_or_historical_start_mismatch_blocks(self):
        self.receipt['command'] = self.receipt['command'] + ['--changed']
        with self.assertRaises(ValueError):
            self.validate()
        self.receipt['command'] = self.receipt['command'][:-1]
        self.receipt['process_start_ticks'] = 999
        with self.assertRaises(ValueError):
            self.validate()


    def test_boot_wall_clock_drift_does_not_change_kernel_process_identity(self):
        identity = self.validate()
        boot_time = self.proc / 'stat'
        original_boot = int(boot_time.read_text().split()[1])
        boot_time.write_text(f'btime {original_boot + 5}\n')
        model_identity.assert_live_model_binding(identity, session=self.session)
        boot_time.write_text(f'btime {original_boot - 5}\n')
        model_identity.assert_live_model_binding(identity, session=self.session)
        self.set_start(1001)
        with self.assertRaises(RuntimeError):
            model_identity.assert_live_model_binding(identity, session=self.session)


if __name__ == '__main__':
    unittest.main()
