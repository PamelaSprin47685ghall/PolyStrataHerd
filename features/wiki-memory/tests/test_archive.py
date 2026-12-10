import os
from pathlib import Path
import tempfile
import unittest

from wiki_memory.archive import Archives


class ArchiveTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.identity = dict(engine="a"*64, weights="b"*64, renderer="c"*64, config="d"*64)
        self.archives = Archives(self.root, self.identity)

    def writer(self, path):
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as file:
            file.write(b"native")
        return {"tokens": 2, "bytes": 6}

    def test_owner_revision_tokens_and_engine_all_key_the_archive(self):
        path = self.archives.save("alpha", 1, [1, 2], self.writer)
        self.assertEqual(self.archives.get("alpha", 1, [1, 2]), path)
        for key in (("beta", 1, [1, 2]), ("alpha", 2, [1, 2]), ("alpha", 1, [1, 3])):
            self.assertIsNone(self.archives.get(*key))
        changed = Archives(self.root, {**self.identity, "weights": "0"*64})
        self.assertIsNone(changed.get("alpha", 1, [1, 2]))

    def test_incomplete_receipt_does_not_replace_valid_archive(self):
        self.archives.save("alpha", 1, [1, 2], self.writer)

        def incomplete(path):
            self.writer(path)
            return {"tokens": 1, "bytes": 6}

        with self.assertRaises(ValueError):
            self.archives.save("alpha", 1, [1, 2], incomplete)
        self.assertEqual(self.archives.get("alpha", 1, [1, 2]).read_bytes(), b"native")
        self.assertEqual(len(list(self.root.iterdir())), 1)

    def test_untrusted_file_and_bad_token_rejected(self):
        path = self.archives.path("alpha", 1, [1, 2])
        path.symlink_to("/etc/hosts")
        self.assertIsNone(self.archives.get("alpha", 1, [1, 2]))
        with self.assertRaises(ValueError):
            self.archives.path("alpha", 1, [True])

    def test_capacity_evicts_older_archives_and_preserves_unmanaged_files(self):
        cache = Archives(self.root, self.identity, max_bytes=6)
        cache.save("alpha", 1, [1, 2], self.writer)
        unmanaged = self.root / "manual.state"
        unmanaged.write_bytes(b"not managed")
        cache.save("alpha", 2, [1, 2], self.writer)
        self.assertIsNone(cache.get("alpha", 1, [1, 2]))
        self.assertIsNotNone(cache.get("alpha", 2, [1, 2]))
        self.assertEqual(unmanaged.read_bytes(), b"not managed")

    def test_exact_anchor_is_separate_from_any_wiki_revision(self):
        anchor = self.archives.save("alpha", None, [1, 2], self.writer)
        self.assertEqual(self.archives.get("alpha", None, [1, 2]), anchor)
        self.assertIsNone(self.archives.get("other", None, [1, 2]))
        self.assertIsNone(self.archives.get("alpha", None, [1, 3]))
        self.assertIsNone(self.archives.get("alpha", 1, [1, 2]))
