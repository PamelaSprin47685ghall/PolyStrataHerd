import unittest
from wiki_memory.donor_span import Donor,Transfer,plan


class TestDonorSpan(unittest.TestCase):
    def test_selects_second_rendered_occurrence_and_boundary_repairs(self):
        # The target's edge tokens include neighboring bytes; its interior
        # token matches exactly the specifically marked second occurrence.
        tokens={0:b"Hello ",1:b'"x',2:"汉".encode(),3:b'y"',4:b"END",
                5:b"x",6:b"y",7:b" "}
        payload="x汉y".encode()
        target=(0,1,2,3,4)
        receipt=(5,2,6,7,5,2,6)
        donor=plan(target,receipt,(7,7+len(payload)),(6,6+len(payload)),tokens.__getitem__)
        self.assertEqual(donor,Donor(Transfer(2,5,1),(1,),(3,)))

    def test_escaped_payload_cannot_be_grafted_from_incompatible_renderer(self):
        tokens={1:b"a\\b",2:b"a\\\\b"}
        with self.assertRaisesRegex(ValueError,"payload bytes differ"):
            plan([1],[2],(0,3),(0,4),tokens.__getitem__)

    def test_missing_bpe_match_produces_a_visible_local_edit(self):
        tokens={1:b"xy",2:b"x",3:b"y"}
        self.assertEqual(plan([1],[2,3],(0,2),(0,2),tokens.__getitem__),Donor(None,(1,),()))

    def test_empty_payload_does_not_claim_a_crossing_token(self):
        tokens={1:b"xy"}
        self.assertEqual(plan([1],[1],(1,1),(1,1),tokens.__getitem__),Donor(None,(),()))
