import tempfile
import unittest
from pathlib import Path

from wiki_memory.native_server import engine_config_key


class NativeIdentityTests(unittest.TestCase):
    def test_token_table_bound_by_contents_not_archive_location(self):
        with tempfile.TemporaryDirectory() as tmp:
            left = Path(tmp, "left.hex")
            right = Path(tmp, "right.hex")
            left.write_bytes(b"61\n62\n")
            right.write_bytes(left.read_bytes())

            def identity(path, experts="704"):
                return engine_config_key(["--kv", "q8_0"], {
                    "HERD_WIKI_TOKEN_BYTES": str(path),
                    "STRATA_GPU_EXPERTS": experts,
                })

            first = identity(left)
            self.assertEqual(first, identity(right))
            self.assertNotEqual(first, identity(right, experts="768"))
            right.write_bytes(b"61\n63\n")
            self.assertNotEqual(first, identity(right))
