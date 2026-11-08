import unittest
from token_report import breakdown


class TokenTests(unittest.TestCase):
    def test_glm_flat_reasoning_is_subset_of_completion(self):
        result = breakdown({'prompt_tokens': 618, 'completion_tokens': 239, 'total_tokens': 857,
                            'reasoning_tokens': 173, 'prompt_tokens_details': None})
        self.assertEqual(result['reasoning_tokens'], 173)
        self.assertEqual(result['non_reasoning_output_tokens'], 66)
        self.assertEqual(result['output_tokens_including_reasoning'], 239)
        self.assertTrue(result['total_equals_input_plus_output'])
        self.assertIsNone(result['cached_input_tokens'])

    def test_deepseek_nested_reasoning(self):
        result = breakdown({'prompt_tokens': 748, 'completion_tokens': 199, 'total_tokens': 947,
                            'completion_tokens_details': {'reasoning_tokens': 107},
                            'prompt_tokens_details': {'cached_tokens': 0}})
        self.assertEqual(result['reasoning_tokens'], 107)
        self.assertEqual(result['non_reasoning_output_tokens'], 92)
        self.assertEqual(result['cached_input_tokens'], 0)

    def test_missing_is_unknown_zero_is_real_zero(self):
        self.assertIsNone(breakdown({})['reasoning_tokens'])
        self.assertEqual(breakdown({'completion_tokens': 4, 'reasoning_tokens': 0})['reasoning_tokens'], 0)


if __name__ == '__main__':
    unittest.main()
