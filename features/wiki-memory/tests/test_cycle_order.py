import unittest
from wiki_memory.cycle_order import canonical_cycle


class TestCycleOrder(unittest.TestCase):
    def test_arbitrary_start_preserves_exact_kernel_order_and_row_mapping(self):
        pages=(("c",13),("a",12),("b",13),("d",2))
        ref=None
        for offset in range(len(pages)):
            cycle=pages[offset:]+pages[:offset]
            order=canonical_cycle(cycle)
            picked=[cycle[i] for i in order.indices]
            mapping={entry[0]:span for entry,span in zip(cycle,order.spans,strict=True)}
            if ref is None:
                ref=(picked,mapping)
            self.assertEqual((picked,mapping),ref)
        self.assertEqual(ref[0],[("a",12),("b",13),("d",2),("c",13)])

    def test_not_permutation_invariance_and_duplicate_titles_rejected(self):
        self.assertNotEqual(canonical_cycle((("a",1),("b",2),("c",3))).spans,
                            canonical_cycle((("b",2),("a",1),("c",3))).spans)
        with self.assertRaises(ValueError):
            canonical_cycle((("a",3),("a",1)))
