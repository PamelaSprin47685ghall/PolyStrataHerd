from threading import Event
import unittest

from wiki_memory.native_checkpoint import CheckpointEngine, Replay


class Refused(Exception):
    pass


class FakeEngine:
    batch = 0
    disk_sessions = True

    def __init__(self, log):
        self.log = log

    def generate(self, ids, new, sampling, cancel, *, prefill_only):
        self.log.append(("prefill", ids, new, prefill_only))
        self.last = {"prompt_read": len(ids)}
        yield None

    def session_file(self, action, path):
        self.log.append((action, path))
        if path == "refused":
            raise Refused("archive rejected")
        return {"tokens": 2}


class FakeArchives:
    def __init__(self, path=None):
        self.saved = path

    def get(self, owner, revision, ids):
        return self.saved

    def save(self, owner, revision, ids, writer):
        self.saved = "archive"
        writer(self.saved)
        return self.saved


class ControllerTest(unittest.TestCase):
    def setUp(self):
        self.log = []
        self.archives = FakeArchives()
        self.engine = CheckpointEngine(FakeEngine(self.log), self.archives, Refused, min_tokens=2)

    def call(self, anchor):
        def generate():
            self.log.append("generate")
            yield "result"
        return list(self.engine.run("tenant", 3, [1, 2, 3], anchor, Event(),
                                    generate, self.log.append))

    def test_prefill_before_save_counted_then_restore_before_next_generation(self):
        self.assertEqual(self.call(2), [None, "result"])
        self.assertEqual(self.log, [("prefill", [1, 2], 0, True), ("save", "archive"),
                                   Replay("saved", 2, 2), "generate"])
        self.log.clear()
        self.assertEqual(self.call(2), ["result"])
        self.assertEqual(self.log, [("restore", "archive"), Replay("restored", 2), "generate"])

    def test_refused_or_no_anchor_still_goes_through_normal_generation(self):
        self.archives.saved = "refused"
        self.assertEqual(self.call(2), ["result"])
        self.assertEqual(self.log, [("restore", "refused"), Replay("refused"), "generate"])
        self.log.clear()
        self.assertEqual(self.call(3), ["result"])
        self.assertEqual(self.log, [Replay("bypass"), "generate"])

    def test_only_fresh_engine_loads_disk_and_live_resume_is_left_to_native(self):
        self.engine.engine.gen = 7
        self.call(2)
        self.log.clear()
        self.assertEqual(self.call(2), ["result"])
        self.assertEqual(self.log, [Replay("resident"), "generate"])
        self.engine.engine.gen = 8
        self.log.clear()
        self.assertEqual(self.call(2), ["result"])
        self.assertEqual(self.log, [("restore", "archive"), Replay("restored", 2), "generate"])
