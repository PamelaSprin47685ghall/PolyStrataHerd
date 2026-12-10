from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from wiki_memory.loop import Call, Mutation, encode, execute
from wiki_memory.mutation_plan import verify_receipts
from wiki_memory.store import Store


class VerifyReceipts(unittest.TestCase):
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
