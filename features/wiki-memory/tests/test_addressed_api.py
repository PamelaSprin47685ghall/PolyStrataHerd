from contextlib import nullcontext
from io import StringIO
import queue
from threading import RLock
import types
import unittest

from wiki_memory.addressed_api import import_image, resident_query
from wiki_memory.loop import ProtocolError


class Fake:
    def __init__(self,line):
        self.wlock=RLock()
        self.proc=types.SimpleNamespace(stdin=StringIO())
        self.lines=queue.Queue()
        self.lines.put(line)
        self.ended=False
    def _exclusive_control(self):
        return nullcontext()
    def end_for_restart(self):
        self.ended=True


class TestImport(unittest.TestCase):
    def test_import_must_ack_exact_row_count(self):
        good=Fake("WIKI_IMAGE_IMPORTED 3 19")
        self.assertEqual(import_image(good,[7,8,2]),19)
        self.assertEqual(good.proc.stdin.getvalue(),"WIKI_IMPORT_IMAGE 7,8,2\n")
        bad=Fake("WIKI_IMAGE_IMPORTED 2 19")
        with self.assertRaisesRegex(ProtocolError,"rejected"):
            import_image(bad,[7,8,2])
        self.assertTrue(bad.ended)

    def test_reject_invalid_public_control_tokens(self):
        for ids in ((1,"3\nQUIT"),(True,2),()):
            f=Fake("ignored")
            with self.assertRaises(ProtocolError):
                import_image(f,ids)
            self.assertEqual(f.proc.stdin.getvalue(),"")


class TestResidentWindow(unittest.TestCase):
    def test_external_prefix_retains_block_phase_and_real_tail(self):
        self.assertEqual(resident_query(3579,3606,24,256),19)
        self.assertEqual(resident_query(3579,3606,24,4096),3579)
        self.assertEqual(resident_query(3564,3591,24,256),16)
        with self.assertRaisesRegex(ValueError,"working window"):
            resident_query(3579,3800,50,256)
        with self.assertRaisesRegex(ValueError,"working window"):
            resident_query(3500,4000,20,8192)
