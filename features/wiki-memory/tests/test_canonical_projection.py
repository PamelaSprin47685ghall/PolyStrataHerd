import unittest

from wiki_memory.canonical_projection import plan_prefix, request_segment, dynamic_tools
from wiki_memory.loop import schemas, wiki_projection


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


    def test_request_schema_and_effort_live_outside_stable_wiki(self):
        pages={"A":"alpha"}
        read=[{"role":"user","content":"query"}]
        req={"messages":wiki_projection(pages)+read,"tools":schemas(),"reasoning_effort":"none"}
        self.assertEqual(request_segment(pages,req),(req,False))
        varied={**req,"tools":schemas()+[{"type":"function","function":{"name":"check"}}],
                "reasoning_effort":"high"}
        suffix,split=request_segment(pages,varied)
        self.assertTrue(split)
        self.assertEqual(suffix,{**varied,"messages":read})
        self.assertEqual(varied["messages"],wiki_projection(pages)+read)
        with self.assertRaisesRegex(ValueError,"canonical Wiki"):
            request_segment({"A":"changed"},varied)


    def test_external_segment_does_not_repeat_the_fixed_tools(self):
        external={"type":"function","function":{"name":"check"}}
        self.assertEqual(dynamic_tools(schemas()+[external]),[external])
        self.assertEqual(dynamic_tools(schemas()),[])
