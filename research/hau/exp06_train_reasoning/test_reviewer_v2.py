import copy
import json
import unittest
from unittest.mock import patch

from blind_contract import teacher_packet
from reviewer_v2 import ReviewerV2, REVIEW_V2_SCHEMA, DISABLED_REVIEW_TOOLS, disabled_review_tools, validate_review_v2


class ReviewerV2Tests(unittest.TestCase):


    def test_disabled_descriptor_is_detached_for_offline_audit(self):
        tools = disabled_review_tools()
        self.assertEqual(tools, DISABLED_REVIEW_TOOLS)
        tools[0]['function']['parameters']['properties'].clear()
        self.assertEqual(disabled_review_tools()[0]['function']['parameters'], REVIEW_V2_SCHEMA)

    def test_error_capture_opt_in_does_not_change_legacy_default(self):
        from blind_generate import BlindModal
        self.assertFalse(getattr(BlindModal, 'capture_sanitized_http_errors', False))
        self.assertTrue(client().capture_sanitized_http_errors)


if __name__ == '__main__': unittest.main()
