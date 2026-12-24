from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import unittest

from wiki_memory.weight_identity import identity


class TestWeightsIdentity(unittest.TestCase):
    def test_hashes_ordered_split_set_not_only_first_shard(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            a,b=(root/f"qwen-{i:05d}-of-00002.gguf" for i in (1,2))
            a.write_bytes(b"fixed"); b.write_bytes(b"old")
            md=lambda p: {"split.no":0 if p==a else 1,"split.count":2}
            old=identity(a,md)
            b.write_bytes(b"new")
            self.assertNotEqual(identity(a,md),old)
            with self.assertRaisesRegex(ValueError,"non-first"):
                identity(b,md)
            with self.assertRaisesRegex(ValueError,"sibling metadata"):
                identity(a,lambda p:{"split.no":0,"split.count":2})
            b.unlink()
            with self.assertRaises(FileNotFoundError):
                identity(a,md)

    def test_single_file_address_unchanged(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/"merged.gguf"
            p.write_bytes(b"fixture")
            self.assertEqual(identity(p,lambda _:{}),hashlib.sha256(b"fixture").hexdigest())
