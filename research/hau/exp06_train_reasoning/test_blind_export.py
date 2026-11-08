import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile
import blind_export as e
from blind_contract import teacher_packet
from prepare import save, file_hash
from test_blind_pipeline import fixture


class BlindExportTests(unittest.TestCase):

    def test_provider_absence_and_conflict_are_not_fabricated(self):
        row,_,_=fixture()
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);raw_provider(out,row,None)
            self.assertEqual(e.provider_record(out,row)['status'],'not_returned')
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);raw_provider(out,row,'one','two')
            got=e.provider_record(out,row)
            self.assertEqual(got['status'],'conflicting_fields')
            self.assertIsNone(got['text'])
            self.assertEqual(set(got['conflicting_texts'].values()),{'one','two'})


if __name__=='__main__':unittest.main()
