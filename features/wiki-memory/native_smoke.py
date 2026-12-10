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


if __name__ == "__main__":
    unittest.main()
