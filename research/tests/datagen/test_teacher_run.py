import asyncio
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock


from modules.datagen import teacher_run
from modules.datagen.teacher_packets import build_job_inputs
from test_teacher_packets import reference, request, write_folder


class TeacherRunTests(unittest.TestCase):


    def test_resume_never_resends_an_attempt(self):
        self.assertEqual(self.run_cli(FakeClient(passing=False), '--max-requests', '3', '--max-attempts', '3'), 3)
        first = [(r['key'], r['attempt']) for r in self.rows()]
        self.assertEqual(len(first), 3)
        self.run_cli(FakeClient(passing=False), '--max-requests', '3', '--max-attempts', '3')
        pairs = [(r['key'], r['attempt']) for r in self.rows()]
        self.assertEqual(len(pairs), len(set(pairs)))


if __name__ == '__main__':
    unittest.main()
