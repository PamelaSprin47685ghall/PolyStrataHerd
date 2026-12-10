import unittest

from exact_answer import matches


class AnswerTest(unittest.TestCase):
    def test_exact_two_labels(self):
        self.assertTrue(matches("new, retained<|im_end|>", "new", "retained"))

    def test_bad_order_duplicates_or_extra_text_do_not_pass(self):
        for result in ("retained, new", "new, retained, retained", "new, retained and old",
                       "<think>new</think>, retained", "new, retained<|im_end|>more"):
            with self.subTest(result=result):
                self.assertFalse(matches(result, "new", "retained"))


if __name__ == "__main__":
    unittest.main()
