import unittest

from wiki_memory.canonical_projection import plan_prefix
from wiki_memory.loop import wiki_projection


class TestCanonicalProjection(unittest.TestCase):
    def test_exact_native_boundaries_and_display_order(self):
        pages={"Z":"last alphabetically","A":"first alphabetically"}
        messages=wiki_projection(pages)+[{"role":"user","content":"ask"}]
        class Renderer:
            def resolve_prefix(self,spec,*_):
                return {"tokens":spec["messages"]*3+1}
        tokens=list(range(24))
        a=plan_prefix(pages,messages,[],{},tokens,Renderer())
        self.assertEqual(a.pages,(("Z",7,13),("A",13,19)))
        self.assertEqual(a.ids,tuple(tokens[:19]))
        messages[-2]={"role":"user","content":"not the canonical tool result"}
        with self.assertRaisesRegex(ValueError,"canonical"):
            plan_prefix(pages,messages,[],{},tokens,Renderer())
