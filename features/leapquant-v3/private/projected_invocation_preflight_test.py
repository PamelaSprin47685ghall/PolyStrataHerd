from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import projected_invocation_preflight as p


class LaunchLintTest(unittest.TestCase):
    def test_missed_basename_fails_before_all_io(self):
        with self.assertRaisesRegex(ValueError,"projected-p57.*leap-exposed-projection-p57-v1"):
            p.invocation(Path("/absent/model"),Path("/absent/projected-p57"),Path("/absent/stage"))

    def test_canonical_argv_and_no_creation(self):
        with tempfile.TemporaryDirectory(prefix="leap preflight ") as d:
            root=Path(d)
            m=root/"synthetic unsafe to run.gguf"
            m.touch()
            b=root/p.runner.POLICY["job"]
            supervisor=root/"supervisor"
            supervisor.mkdir()
            for name in p.FILES:
                content = (p.runner.encoded(p.runner.POLICY)
                           if name == "projected_source_policy.json" else name.encode())
                (supervisor/name).write_bytes(content)
            manifest = "".join(f"{p.io.sha((supervisor/name).read_bytes())}  {name}\n"
                               for name in sorted(p.FILES)).encode()
            (supervisor/"SHA256SUMS").write_bytes(manifest)
            with patch.object(p, "MANIFEST", p.io.sha(manifest)):
                args=p.invocation(m,b,supervisor)
                self.assertEqual(args[-4:],["--model",str(m),"--bundle",str(b)])
                self.assertEqual(p.shlex.split(p.shlex.join(args)),args)
                self.assertFalse(b.exists())
                (supervisor/"projected_source_run.py").write_bytes(b"tampered")
                with self.assertRaisesRegex(ValueError,"changed or unexpected"):
                    p.invocation(m,b,supervisor)
                b.symlink_to(root/"absent")
                with self.assertRaisesRegex(ValueError,"already exists"):
                    p.invocation(m,b,supervisor)

    def test_missing_or_wrong_stage(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            m=root/"synthetic"
            m.touch()
            b=root/p.runner.POLICY["job"]
            (root/"SHA256SUMS").touch()
            with self.assertRaisesRegex(ValueError,"package pin"):
                p.invocation(m,b,root)


if __name__=="__main__":
    unittest.main()
