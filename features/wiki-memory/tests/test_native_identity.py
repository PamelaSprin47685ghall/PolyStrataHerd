import tempfile
import unittest
from pathlib import Path

from wiki_memory.native_server import addressed_worker_manifest, engine_config_key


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

    def test_worker_helper_changes_invalidate_addressed_images_but_moves_do_not(self):
        from shutil import copytree

        with tempfile.TemporaryDirectory() as tmp:
            left = Path(tmp, "left")
            left.mkdir()
            workers = ("addressed_qsa_daemon.py", "cyclic_gdn_worker.py",
                       "cyclic_qsa_worker.py")
            dependencies = ("addressed_qsa_worker.py", "addressed_qsa.py",
                            "global_qsa.py", "packed_qsa_rows.py", "qsa_edit.py",
                            "cyclic_gdn_layer.py", "gdn_groups.py", "circular_qsa.py")
            for name in workers + dependencies:
                (left / name).write_text(name)
            right = Path(tmp, "right")
            copytree(left, right)

            def binding(root):
                return addressed_worker_manifest(tuple(root / name for name in workers))

            first = binding(left)
            self.assertEqual(first, binding(right))
            (right / "gdn_groups.py").write_text("different numerical solver")
            self.assertNotEqual(first, binding(right))
            (right / "gdn_groups.py").unlink()
            with self.assertRaises(FileNotFoundError):
                binding(right)

    def test_pinned_host_mirror_policy_is_part_of_image_engine_config(self):
        default = engine_config_key([], {"HERD_MODULES": "none"})
        mapped = engine_config_key([], {"HERD_MODULES": "none", "STRATA_POLY_MIRROR": "0"})
        self.assertNotEqual(default, mapped)
