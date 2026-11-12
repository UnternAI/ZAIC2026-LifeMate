import unittest
from types import SimpleNamespace
from scripts import asr_public_wer as x


class PublicDiagnosticTests(unittest.TestCase):

    def test_exact_join_preserves_history_then_current_without_reference(self):
        items,refs=self.fixture()
        got=x.align(items,refs)
        self.assertEqual([r['kind'] for r in got],['history','current'])
        self.assertTrue(all(set(r)=={'id','audio','kind'} for r in got))


    def test_rejects_duplicate_audio_and_sessions(self):
        items,refs=self.fixture()
        with self.assertRaises(ValueError): x.align(items*2,refs)
        items[0]['history'][0]['audio']=items[0]['audio']
        with self.assertRaises(ValueError): x.align(items,refs)


if __name__=='__main__': unittest.main()
