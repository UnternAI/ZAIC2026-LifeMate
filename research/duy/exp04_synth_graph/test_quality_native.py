import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from thinking_quality.native_protocol import extract_turn, attach_results


class NativeTests(unittest.TestCase):

    def test_only_actual_public_reasoning_is_target(self):
        req,raw=self.fixture();t=extract_turn(req,raw,0)
        self.assertEqual(t['reasoning']['kind'],'exposed_reasoning')
        self.assertEqual(t['tool_calls'][0]['name'],'food_delivery.list_restaurants')
        self.assertEqual(t['prefix'],req['messages'])
        self.assertNotIn('reasoning',req['messages'][0])

    def test_truncation_is_not_a_completed_thinking_turn(self):
        req,raw=self.fixture();raw['choices'][0]['finish_reason']='length'
        with self.assertRaises(ValueError):extract_turn(req,raw,0)

    def test_missing_native_thinking_cannot_be_filled_from_rationale(self):
        req,raw=self.fixture();raw['choices'][0]['message']['reasoning']=''
        with self.assertRaises(ValueError):extract_turn(req,raw,0)


    def test_missing_result_fails_closed(self):
        req,raw=self.fixture()
        with self.assertRaises(ValueError):attach_results([extract_turn(req,raw,0)],[])

if __name__=='__main__':unittest.main()
