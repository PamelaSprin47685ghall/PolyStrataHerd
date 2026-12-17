import unittest

from wiki_memory.donor_rows import exact_span


class TestReceiptSpan(unittest.TestCase):
    def test_only_the_real_receipt_is_eligible(self):
        self.assertEqual(exact_span([6,7],[0,6,7,9,6,7,8],4,3),(1,2))
        self.assertIsNone(exact_span([6,7],[0,6,7,9,8],4,3))

    def test_ambiguity_and_missing_exact_seam_choose_fallback(self):
        self.assertIsNone(exact_span([6,7],[0,6,7,6,7],1,1))
        self.assertIsNone(exact_span([6,9],[0,6,7,8],1,1))
