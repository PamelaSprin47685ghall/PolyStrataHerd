from pathlib import Path
import tempfile
import unittest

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
            args=p.invocation(m,b,p.SUP)
            self.assertEqual(args[-4:],["--model",str(m),"--bundle",str(b)])
            self.assertEqual(p.shlex.split(p.shlex.join(args)),args)
            self.assertFalse(b.exists())
            b.symlink_to(root/"absent")
            with self.assertRaisesRegex(ValueError,"already exists"):
                p.invocation(m,b,p.SUP)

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
