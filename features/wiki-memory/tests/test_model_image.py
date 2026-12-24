from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from wiki_memory.model_image import Images,ModelImage,PageData,digest,canonical
from wiki_memory.row_map import Layout,Span
from wiki_memory.store import Store,Conflict


class TestImages(unittest.TestCase):
    def setUp(self):
        self.root=Path(self.enterContext(TemporaryDirectory()))
        self.store=Store(self.root/"wiki.sqlite")
        self.depot=Images(self.root/"objects","private")
        self.model="a"*64
        self.tokens="b"*64

    def example(self, revision=1):
        p=PageData(5,self.depot.put_bytes(b"kv"),self.depot.put_bytes(b"idx"))
        ident=digest(canonical([p.rows,p.kv,p.index]))
        state=self.depot.put_bytes(b"recurrent")
        return ModelImage(Layout((Span(ident,0,5,0),)),{ident:p},state,
                          self.tokens,self.model,revision)

    def test_validate_reopen_reuses_objects_and_rejects_bad_identity(self):
        im=self.example()
        name=self.depot.seal(im)
        self.store.commit("private",self.store.read("private"),{"a":"b"},model_image=name)
        restored=Images(self.root/"objects","private")
        snapshot=Store(self.root/"wiki.sqlite").read("private")
        self.assertEqual(restored.load(snapshot.model_image,revision=snapshot.revision,
                                      model=self.model,token_digest=self.tokens),im)
        for rev, model, tokens in ((2,self.model,self.tokens),(1,"c"*64,self.tokens),
                                   (1,self.model,"c"*64)):
            with self.assertRaisesRegex(ValueError,"does not match"):
                restored.load(name,revision=rev,model=model,token_digest=tokens)
        with self.assertRaises(FileNotFoundError):
            Images(self.root/"objects","other").load(name,revision=1,model=self.model,token_digest=self.tokens)

    def test_failed_or_stale_commit_does_not_publish_staging(self):
        orig=self.store.read("private")
        name=self.depot.seal(self.example())
        self.assertIsNone(self.store.read("private").model_image)
        self.store.commit("private",orig,{"winner":"page"})
        with self.assertRaises(Conflict):
            self.store.commit("private",orig,{"loser":"staged"},model_image=name)
        self.assertIsNone(self.store.read("private").model_image)

    def test_corrupt_content_is_rejected(self):
        im=self.example()
        name=self.depot.seal(im)
        p=self.depot.root/im.recurrent
        p.chmod(0o600)
        p.write_bytes(b"corrupted")
        p.chmod(0o400)
        with self.assertRaisesRegex(ValueError,"corrupt"):
            self.depot.load(name,revision=1,model=self.model,token_digest=self.tokens)
