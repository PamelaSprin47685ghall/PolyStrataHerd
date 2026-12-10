from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from wiki_memory.addressed_publisher import separate_donor_tail
from wiki_memory.loop import Call, Mutation, encode, execute
from wiki_memory.mutation_plan import verify_receipts
from wiki_memory.store import Store


class VerifyReceipts(unittest.TestCase):
    def test_synthetic_donor_rows_do_not_advance_the_committed_receipt_state(self):
        actual = (10, 11, 12, 99)  # 99 opens generation on this rendering.
        extended = (10, 11, 12, 20, 21, 22)
        receipt, donor_tail = separate_donor_tail(actual, extended, 3, (31, 32))
        self.assertEqual(receipt, (10, 11, 12))
        self.assertEqual(receipt + donor_tail, (*extended, 31, 32))

    def test_donor_cannot_change_retained_receipt_tokens(self):
        for boundary in (0, 3, 5):
            with self.subTest(boundary=boundary), self.assertRaisesRegex(ValueError, "receipt"):
                separate_donor_tail((1, 2, 3), (1, 2, 9, 4, 5), boundary)

    def test_same_value_recreated_in_different_order_has_new_revision(self):
        old = {"Marigold": "copper", "Birch": "silver"}
        new = dict(old)
        receipts=[]
        for op, args in (
            ("delete", {"title":"Marigold"}),
            ("create", {"title":"Marigold","body":"copper"}),
        ):
            call=Call(op,"wiki__"+op,encode(args))
            receipts.append(Mutation(call,encode(execute(new,call))))
        steps=verify_receipts(old, new, receipts)
        self.assertEqual(steps[0].before, tuple(old.items()))
        self.assertEqual(steps[0].after, steps[1].before)
        self.assertEqual(steps[1].after, tuple(new.items()))
        self.assertEqual(tuple(new), ("Birch","Marigold"))

        with TemporaryDirectory() as tmp:
            db=Store(Path(tmp)/"wiki.db")
            db.commit("test",db.read("test"),old)
            snapshot=db.read("test")
            db.commit("test",snapshot,new,model_image="a"*64,
                      audit=tuple((s.operation,s.title) for s in steps))
            new_snapshot=db.read("test")
            self.assertEqual(new_snapshot.revision,snapshot.revision+1)
            self.assertEqual(tuple(new_snapshot.pages),tuple(new))
            self.assertEqual(len(db.audit("test",new_snapshot.revision)),2)

        with self.assertRaisesRegex(ValueError,"requested revision"):
            verify_receipts(old, old, receipts)
        with self.assertRaisesRegex(ValueError,"authoritative mutation"):
            verify_receipts(old, new, [receipts[0], Mutation(receipts[1].call,
                                                            '{"ok":true}')])
