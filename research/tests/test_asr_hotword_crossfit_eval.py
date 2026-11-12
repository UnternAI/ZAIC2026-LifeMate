import json
import tempfile
import unittest
from pathlib import Path

from scripts import asr_hotword_crossfit_eval as ev


def row(sid, arm, edits, words=10, text="a", history=True, key_hit=False):
    return dict(id=sid, arm=arm, word_edits=edits, ref_words=words, exact=int(edits == 0), n_hotwords=2,
                hot_in_ref=1, hot_inserted=0, has_history=history, legacy_key_hit=key_hit, text=text)


class CrossfitEvalTests(unittest.TestCase):
    def test_edit_distance(self):
        self.assertEqual(ev.edits(list("abc"), list("abc")), 0)
        self.assertEqual(ev.edits(list("abc"), list("axcd")), 2)


if __name__ == "__main__":
    unittest.main()
