"""Synthetic bounded map and fd-info checks only; never touches proc or HIP."""
import unittest

from stage3_q400_boundary_maps import compare_required_snapshot, compare_snapshot


MAPS = (b"00100000-00101000 r-xp 00000000 08:01 11 /private/image\n"
        b"00200000-00201000 r-xp 00000100 08:01 12 /opt/runtime library.so\n"
        b"00300000-00302000 r--p 00000000 08:01 13 /private/model.gguf\n"
        b"00302000-00303000 r--p 00002000 08:01 13 /private/model.gguf\n"
        b"00400000-00401000 r-xp 00000000 00:00 0 [vdso]\n")
ARGS = dict(executable=(8,1,11), approved_exec_files={(8,1,12)}, model=(8,1,13),
            size=12000, model_fds=(((8,1,13),b"pos:\t0\nflags:\t0100000\n"),))


class Boundary(unittest.TestCase):
    def test_exact_paused_scope(self):
        compare_snapshot(MAPS, **ARGS)

    def test_required_scope_never_qualifies_extras(self):
        extras=MAPS+b"00500000-00501000 r-xp 00000000 08:01 14 /lib/late.so\n"
        scope={k:v for k,v in ARGS.items() if k!="approved_exec_files"}
        self.assertEqual(compare_required_snapshot(extras,required_exec_files={(8,1,12)},**scope),
                         (((8,1,14),b"/lib/late.so"),))
        with self.assertRaises(ValueError):
            compare_snapshot(extras,**ARGS)
        with self.assertRaises(ValueError):
            compare_required_snapshot(extras,required_exec_files={(8,1,120)},**scope)

    def test_exec_refusals(self):
        for old,new in ((b"08:01 12",b"08:01 99"),
                        (b"library.so\n",b"library.so (deleted)\n"),
                        (b"00201000 r-xp",b"00201000 rwxp")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                compare_snapshot(MAPS.replace(old,new), **ARGS)

    def test_model_refusals(self):
        for opts in ({"size":65536},{"model_fds":()},
                     {"model_fds":(((8,1,13),b"flags:\t0100002\n"),)},
                     {"model_fds":(((8,1,13),b"flags:\t010000000\n"),)}):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                compare_snapshot(MAPS, **(ARGS | opts))
        with self.assertRaises(ValueError):
            compare_snapshot(MAPS.replace(b"r--p",b"r--s"), **ARGS)


if __name__=="__main__":
    unittest.main()
