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

    def test_new_revision_can_replay_exact_earlier_page_but_not_its_old_suffix(self):
        log = []
        engine = FakeEngine(log)
        engine.gen = 1

        class Store:
            def __init__(self):
                self.saved = {}

            def get(self, owner, revision, ids):
                return self.saved.get((owner, revision, tuple(ids)))

            def save(self, owner, revision, ids, writer):
                filename = f"archive-{revision}-{len(ids)}"
                writer(filename)
                self.saved[owner, revision, tuple(ids)] = filename
                return filename

        ctl = CheckpointEngine(engine, Store(), Refused, min_tokens=2)

        def call(revision, tokens):
            return list(ctl.run("tenant", revision, tokens, 3, Event(),
                                lambda: iter(("done",)), log.append, stable_tokens=2))

        call(1, [1, 2, 3, 10])
        self.assertIn(("save", "archive-None-2"), log)
        log.clear()
        engine.gen = 2
        call(2, [1, 2, 9, 10])
        self.assertEqual(log[:2], [("restore", "archive-None-2"), ("prefill", [1, 2, 9], 0, True)])
        self.assertNotIn(("restore", "archive-1-3"), log)
        log.clear()
        call(3, [0, 2, 9, 10])
        self.assertEqual(log[0], ("prefill", [0, 2], 0, True))

    def test_exact_content_archive_is_an_append_anchor_and_delete_endpoint(self):
        class Cache:
            def __init__(self):
                self.saved = {}

            def get(self, owner, revision, ids):
                return self.saved.get((owner, revision, tuple(ids)))

            def save(self, owner, revision, ids, writer):
                filename = f"archive-{revision}-{len(ids)}"
                writer(filename)
                self.saved[owner, revision, tuple(ids)] = filename
                return filename

        log = []
        engine = FakeEngine(log)
        engine.gen = 1
        ctl = CheckpointEngine(engine, Cache(), Refused, min_tokens=2)

        def call(rev, ids, n, stable=0):
            return list(ctl.run("tenant", rev, ids, n, Event(), lambda: iter(("done",)), log.append,
                                stable_tokens=stable, content_addressed=True))

        call(1, [1, 2, 9], 2)
        engine.gen = 2
        log.clear()
        call(2, [1, 2, 3, 9], 3, 2)
        self.assertEqual(log[:2], [("restore", "archive-None-2"), ("prefill", [1, 2, 3], 0, True)])
        engine.gen = 3
        log.clear()
        call(3, [1, 2, 9], 2)
        self.assertEqual(log, [("restore", "archive-None-2"), Replay("restored", 2)])
