import unittest
from wiki_memory.canonical_projection import Prefix
from wiki_memory.mutation_plan import plan
from wiki_memory.row_map import Layout,Span


class TestMutationPlan(unittest.TestCase):
    def test_middle_delete_shifts_logical_but_preserves_physical_suffix(self):
        a,b="a"*64,"b"*64
        old=Prefix((1,2,3,4,5,6,7,8),1,(("X",1,3),("Y",3,6),("Z",6,8)))
        new=Prefix((1,4,5,6,7,8),1,(("Y",1,4),("Z",4,6)))
        edit=plan(old,new,"X",op="delete",repair_tokens=2)
        self.assertEqual((edit.first,edit.old_end,edit.new_end,edit.old_repair_end),(1,3,1,5))
        after=edit.apply(Layout((Span(a,0,8,0),)),(Span(b,7,2,1),))
        self.assertEqual(after.locate(3),(a,5,-2))
        with self.assertRaisesRegex(ValueError,"does not cover"):
            edit.apply(Layout((Span(a,0,8,0),)),())

    def test_repeated_headers_are_owned_by_their_physical_pages(self):
        old=Prefix((0,10,11,101,12,10,11,102,12),1,(("A",1,5),("B",5,9)))
        new=Prefix((0,10,11,102,12),1,(("B",1,5),))
        edit=plan(old,new,"A",op="delete")
        self.assertEqual((edit.first,edit.old_end,edit.new_end),(1,5,1))
        old_layout=Layout((Span("a"*64,0,9,0),))
        self.assertEqual(edit.apply(old_layout,()).locate(1),("a"*64,5,-4))

    def test_first_and_last_page_edits_allow_the_snapshot_scaffold(self):
        empty=Prefix((0,1),2,())
        full=Prefix((0,1,2,3,4,5),4,(("A",4,6),))
        create=plan(empty,full,"A",op="create")
        delete=plan(full,empty,"A",op="delete")
        self.assertEqual((create.first,create.old_end,create.new_end),(2,2,6))
        self.assertEqual((delete.first,delete.old_end,delete.new_end),(2,6,2))

    def test_scope_and_order_fail_closed(self):
        old=Prefix((0,1,2,3,4,5),1,(("A",1,2),("B",2,4),("C",4,6)))
        wrong=Prefix((0,3,2,3,9,8),1,(("A",1,2),("B",2,4),("C",4,6)))
        with self.assertRaisesRegex(ValueError,"outside"):
            plan(old,wrong,"A",op="replace")
        with self.assertRaisesRegex(ValueError,"ordering"):
            plan(old,Prefix(wrong.ids,1,(("A",1,2),("C",2,4),("B",4,6))),"A",op="replace")
