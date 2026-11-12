import tempfile
from pathlib import Path
import unittest
from scripts import asr_public_recover as x


class RecoveryTests(unittest.TestCase):


    def test_incomplete_selection_rejected(self):
        with self.assertRaises(ValueError):
            x.validate_selection([dict(item=dict(id='s'))],[],'legacy')

    def test_legacy_snapshot_must_reproduce_existing_selector(self):
        item=dict(id='s',history=[],context={})
        row=dict(id='s',words=[],backup_words=[])
        x.validate_selection([dict(item=item)],[row],'legacy')
        with self.assertRaises(ValueError):
            x.validate_selection([dict(item=item)],[dict(row,words=['invented'])],'legacy')


if __name__=='__main__': unittest.main()
