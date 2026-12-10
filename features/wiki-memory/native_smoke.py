"""Real pinned upstream HTTP, template & tool parser; scripted model tokens only."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, serve

from wiki_memory.backend import NativeBackend
from wiki_memory.loop import End, run
from wiki_memory.store import Store


def tool(name, **args):
    fields = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in args.items())
    return f"<tool_call>\n<function=wiki__{name}>\n{fields}</function>\n</tool_call>"


class CaptureEngine(MockEngine):
    def __init__(self, tok, scripts):
        super().__init__(tok, scripts)
        self.prompts = []

    def generate(self, ids, *args, **kwargs):
        self.prompts.append(self.tok.decode(ids))
        yield from super().generate(ids, *args, **kwargs)


class NativeIntegration(unittest.TestCase):
    def test_create_recall_replace_cold_recall_and_isolate(self):
        tok = ByteTokenizer()
        template = Path(__file__).resolve().parents[2] / "third_party/upstream/terminal/serve/fixtures/qwen4_template.jinja"
        engine = CaptureEngine(tok, [
            tool("create", title="project", body="MARKER_OLD_781"),
            "stored",
            tool("replace", title="project", old_string="MARKER_OLD_781", new_string="MARKER_NEW_291"),
            "updated",
            tool("keep"),
            "new read",
            tool("keep"),
            "isolated",
        ])
        svc = Service(engine, tok, ChatTemplate(template))
        upstream = serve(svc, port=0)
        self.addCleanup(upstream.server_close)
        self.addCleanup(upstream.shutdown)
        backend = NativeBackend(f"http://127.0.0.1:{upstream.server_port}/v1")
        tmp = self.enterContext(TemporaryDirectory())
        db = Path(tmp) / "wiki.db"

        def turn(key, question):
            req = {"model": svc.model, "messages": [{"role": "user", "content": question}],
                   "reasoning_effort": "none", "max_tokens": 1024}
            events = list(run(Store(db), key, req, backend))
            self.assertEqual(events[-1].reason, "stop")
            self.assertIsInstance(events[-1], End)
            self.assertEqual(events[-1].calls, ())
            self.assertIsNotNone(events[-1].usage)

        turn("a", "initial conversation marker absent from all future calls")
        turn("a", "change the fact")
        turn("a", "read in a fresh session")
        turn("b", "what do you know in a different account?")
        self.assertEqual(len(engine.prompts), 8)
        self.assertIn("<function=wiki__create>", engine.prompts[1])
        self.assertIn('MARKER_OLD_781', engine.prompts[2])
        self.assertIn("<function=wiki__read>", engine.prompts[2])
        self.assertIn('<|im_start|>tool', engine.prompts[2])
        self.assertIn('MARKER_NEW_291', engine.prompts[4])
        self.assertNotIn('MARKER_OLD_781', engine.prompts[4])
        self.assertNotIn("initial conversation marker", engine.prompts[4])
        self.assertNotIn('MARKER_NEW_291', engine.prompts[6])
        self.assertEqual(Store(db).read("a").pages, {"project": "MARKER_NEW_291"})
        self.assertEqual(Store(db).read("b").pages, {})


    def test_gateway_local_backend_uses_native_rendering_on_save_and_restore(self):
        from wiki_memory.archive import Archives
        from wiki_memory.local_backend import LocalBackend
        from wiki_memory.native_checkpoint import CheckpointEngine
        import os
        import json

        class DiskScript(CaptureEngine):
            batch = 0
            disk_sessions = True

            def generate(self, ids, *args, prefill_only=False, **kwargs):
                if not prefill_only:
                    yield from super().generate(ids, *args, **kwargs)
                    return
                self.prefix = list(ids)
                self.last = {"prompt_read": len(ids)}
                yield None

            def session_file(self, action, path):
                self.actions.append(action)
                if action == "save":
                    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as f:
                        json.dump(self.prefix, f)
                else:
                    self.prefix = json.loads(Path(path).read_text())
                return {"tokens": len(self.prefix), "bytes": Path(path).stat().st_size}

        work = Path(self.enterContext(TemporaryDirectory()))
        archives = Archives(work / "cache", {k: "a"*64 for k in ("engine", "renderer", "config", "weights")})
        tok = ByteTokenizer()
        template = Path(__file__).resolve().parents[2] / "third_party/upstream/terminal/serve/fixtures/qwen4_template.jinja"
        store = Store(work / "wiki.db")
        store.commit("owner", store.read("owner"), {"project": "ONLY_WIKI_MARKER"})
        for question, wanted in (("QUESTION_ONE", "save"), ("QUESTION_TWO", "restore")):
            engine = DiskScript(tok, [tool("keep"), "done"])
            engine.actions = []
            service = Service(engine, tok, ChatTemplate(template))
            backend = LocalBackend(service, CheckpointEngine(engine, archives, RuntimeError, min_tokens=1))
            answer = list(run(store, "owner", {
                "model": service.model, "messages": [{"role": "user", "content": question}],
                "reasoning_effort": "none", "max_tokens": 1024,
            }, backend))
            self.assertEqual(answer[-1].reason, "stop")
            self.assertEqual(engine.actions[0], wanted)
            prefix = tok.decode(engine.prefix)
            self.assertIn("ONLY_WIKI_MARKER", prefix)
            self.assertNotIn(question, prefix)


if __name__ == "__main__":
    unittest.main()
