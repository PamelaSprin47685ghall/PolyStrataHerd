import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from wiki_memory.canonical_projection import Prefix
from wiki_memory.image_publish import stage_page, stage_revision
from wiki_memory.model_image import Images
from wiki_memory.row_map import Layout, Span


class PublishTest(unittest.TestCase):
    def test_tail_reassembles_across_addresses_and_prunes_unused_artifacts(self):
        with TemporaryDirectory() as tmp:
            depot=Images(Path(tmp)/"objects","a")

            def page(start):
                raw=np.arange(start,start+12,dtype="<f4").reshape(2,3,2)
                blob=io.BytesIO()
                np.save(blob,raw,allow_pickle=False)
                blob.seek(0)
                key,data=stage_page(depot,3,io.BytesIO(str(start).encode()),blob)
                return key,data,raw

            a,ap,av=page(0)
            b,bp,bv=page(50)
            c,cp,_=page(90)
            layout=Layout((Span(a,0,3,0), Span(b,1,1,21), Span(a,2,1,2)))
            prefix=Prefix((1,2,3,4,5),2,())
            model="a"*64
            recurrent=depot.put_bytes(b"state")
            pointer=stage_revision(depot,layout,{a:ap,b:bp,c:cp},recurrent,
                                   prefix,model,9,ratio=3,layers=2,width=2)
            result=depot.load(pointer,revision=9,model=model,token_digest=prefix.sha)
            self.assertEqual(result.layout,layout)
            self.assertEqual(result.pages,{a:ap,b:bp})
            self.assertEqual(result.recurrent,recurrent)
            with depot.open(result.raw_tail) as f:
                self.assertEqual(f.read(),np.concatenate([bv[:,1:2],av[:,2:3]],axis=1).tobytes())

            with self.assertRaisesRegex(ValueError,"absent physical rows"):
                stage_revision(depot,Layout((Span(a,0,5,0),)),{a:ap},recurrent,
                               prefix,model,9,ratio=3,layers=2,width=2)
