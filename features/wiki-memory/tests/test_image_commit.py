from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from wiki_memory.store import Conflict, Store


class TestModelRevision(unittest.TestCase):
    def test_commit_and_read_exact_revision_pair(self):
        with TemporaryDirectory() as tmp:
            db=Path(tmp)/"wiki.db"
            first, other=Store(db),Store(db)
            initial=first.read("a")
            first.commit("a",initial,{"test":"old"},model_image="a"*64)
            a=other.read("a")
            self.assertEqual((a.revision,a.pages,a.model_image),(1,{"test":"old"},"a"*64))
            other.commit("a",a,{"test":"new"},model_image="b"*64)
            newer=first.read("a")
            self.assertEqual((newer.revision,newer.pages,newer.model_image),
                             (2,{"test":"new"},"b"*64))
            self.assertIsNone(other.read("b").model_image)
            with self.assertRaises(Conflict):
                first.commit("a",a,{"test":"stale"},model_image="c"*64)
            first.commit("a",newer,{"test":"text only"})
            self.assertIsNone(other.read("a").model_image)

    def test_initialize_at_existing_revision_without_writing_text_twice(self):
        with TemporaryDirectory() as tmp:
            s=Store(Path(tmp)/"wiki.db")
            s.commit("a",s.read("a"),{"key":"value"})
            old=s.read("a")
            s.commit("a",old,old.pages,model_image="a"*64)
            exact=s.read("a")
            self.assertEqual((exact.revision,exact.model_image),(1,"a"*64))
            with self.assertRaises(Conflict):
                s.commit("a",old,old.pages,model_image="b"*64)
            s.commit("a",exact,exact.pages)
            self.assertEqual(s.read("a").model_image,"a"*64)
