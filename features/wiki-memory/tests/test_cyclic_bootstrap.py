from types import SimpleNamespace
import unittest
from unittest.mock import patch

from wiki_memory.canonical_projection import Prefix
from wiki_memory.cyclic_bootstrap import CyclicBootstrap
from wiki_memory.row_map import Layout, Span


class TestCyclicBootstrap(unittest.TestCase):
    def stage(self, prefix, geometries=((4,10,128),(4,10,128))):
        bootstrap=object.__new__(CyclicBootstrap)
        bootstrap.scratch=None
        bootstrap.model="test-model"
        calls=[]
        control_id,page_id="a"*64,"b"*64

        def capture(depot,path,label,ids,first,*,cycle=None,save_state=False):
            calls.append((label,ids,first,cycle,save_state))
            if label=="controls":
                return control_id,"control rows","control state" if save_state else None,geometries[0]
            return page_id,"page rows","shared state",geometries[1]

        bootstrap._capture=capture
        depot=SimpleNamespace()
        with patch("wiki_memory.cyclic_bootstrap.stage_revision") as publish:
            result=bootstrap.stage(depot,prefix,4)
        return calls,publish.call_args,result,publish.return_value

    def test_control_rows_are_causal_and_pages_keep_cyclic_rope(self):
        prefix=Prefix(tuple(range(12)),5,(("one",5,7),("two",7,12)))
        calls,publish,result,expected=self.stage(prefix)
        self.assertEqual(calls[0],("controls",tuple(range(5)),0,None,False))
        kind,ids,first,(_,lengths),save=calls[1]
        self.assertEqual((kind,ids,first,lengths,save),("cycle",prefix.ids,5,[5,2,5],True))
        self.assertEqual(publish.args[1:],
                         (Layout((Span("a"*64,0,5,0),Span("b"*64,0,7,5))),
                          {"a"*64:"control rows","b"*64:"page rows"},"shared state",
                          prefix,"test-model",4))
        self.assertEqual(publish.kwargs,dict(ratio=4,layers=10,width=128))
        self.assertIs(result,expected)

    def test_empty_wiki_has_no_synthetic_cycle(self):
        prefix=Prefix(tuple(range(5)),5,())
        calls,publish,_,_=self.stage(prefix)
        self.assertEqual(calls,[("controls",prefix.ids,0,None,True)])
        self.assertEqual(publish.args[1],Layout((Span("a"*64,0,5,0),)))
        self.assertEqual(publish.args[3],"control state")

    def test_incompatible_projection_geometries_are_rejected(self):
        prefix=Prefix(tuple(range(12)),5,(("page",5,12),))
        with self.assertRaisesRegex(ValueError,"geometry differ"):
            self.stage(prefix,((4,10,128),(4,10,64)))
