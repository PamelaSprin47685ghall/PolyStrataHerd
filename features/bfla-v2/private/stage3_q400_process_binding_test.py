"""Tiny artificial header and waitpid-field tests; no executable is run."""
from itertools import product
import os
from pathlib import Path
import tempfile
import unittest

import stage3_q400_process_binding as a
from stage3_q400_same_run import sha


def elf(machine=62):
    # Header shape only; deliberately lacks valid execution sections.
    return a.ELF.pack(b"\x7fELF\x02\x01\x01", 3, machine, 1, 0, 0, 0, 0,
                      a.ELF.size, 0, 0, 0, 0, 0)


class ProcessBinding(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.stage = Path(d.name)
        self.image = self.stage / a.STAGED_NAME["observer"]

    def write(self, data, mode=0o500):
        self.image.unlink(missing_ok=True)
        self.image.write_bytes(data)
        self.image.chmod(mode)

    def test_image_shape_mode_pin_and_role_combinations(self):
        for header, mode, pin, role in product((True, False), repeat=4):
            with self.subTest(combination=(header, mode, pin, role)):
                raw = elf(62 if header else 183)
                self.write(raw, 0o500 if mode else 0o400)
                args = dict(role="observer" if role else "arbitrary", approved_image_pin=sha(raw) if pin else "3"*64)
                if all((header, mode, pin, role)):
                    with a.borrow_image(self.stage, **args) as borrowed:
                        self.assertEqual(Path(borrowed.path).read_bytes(), raw)
                        self.assertEqual(os.fstat(borrowed.pass_fds[0]).st_ino, self.image.stat().st_ino)
                        self.assertEqual(borrowed.sha256, args["approved_image_pin"])
                else:
                    with self.assertRaises(ValueError):
                        with a.borrow_image(self.stage, **args):
                            self.fail("invalid image metadata admitted")

    def test_changes_aliases_and_source_boundary(self):
        raw = elf()
        self.write(raw)
        args = dict(role="observer", approved_image_pin=sha(raw))
        with self.assertRaisesRegex(ValueError, "namespace or write watch"):
            with a.borrow_image(self.stage, **args):
                alternate = self.stage / "swap"
                self.image.rename(alternate)
                alternate.rename(self.image)
        alternate = self.stage / "alias"
        os.link(self.image, alternate)
        with self.assertRaisesRegex(ValueError, "alias"):
            with a.borrow_image(self.stage, **args):
                self.fail("accepted a hard alias")
        self.image.unlink()
        self.image.symlink_to(alternate.name)
        with self.assertRaises(OSError):
            with a.borrow_image(self.stage, **args):
                self.fail("accepted a symlink target")

    def test_wait_for_exact_child_combinations(self):
        cases = (
            (0, {"kind": "exited", "code": 0}),
            (1 << 8, {"kind": "exited", "code": 1}),
            (15, {"kind": "signalled", "signal": 15, "core_dumped": False}),
            (11 | 128, {"kind": "signalled", "signal": 11, "core_dumped": True}),
            (0xffff, None), (0x137f, None), (0x10000, None), (False, None),
        )
        for waited in (1, 2, 0, True):
            for status, expected in cases:
                with self.subTest(waited=waited, status=status):
                    args = dict(expected_pid=1, waited_pid=waited, raw_status=status)
                    if type(waited) is int and waited == 1 and expected is not None:
                        self.assertEqual(a.exact_wait(**args), expected)
                    else:
                        with self.assertRaises(ValueError):
                            a.exact_wait(**args)


if __name__=="__main__":
    unittest.main()
