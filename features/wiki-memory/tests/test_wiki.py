from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from wiki_memory.backend import parse
from wiki_memory.import_pages import load_pages
from wiki_memory.loop import Call, End, ProtocolError, encode, execute, run
from wiki_memory.server import Gateway
from wiki_memory.store import Conflict, Keys, Store


def call(name, **args):
    return Call("call_" + name, "wiki__" + name, encode(args))


def make_request(text="what?", **kw):
    return {"model": "qwen4", "messages": [{"role": "user", "content": text}], **kw}


class Script:
    def __init__(self, *steps):
        self.steps = iter(steps)
        self.requests = []

    def __call__(self, payload):
        self.requests.append(payload)
        return iter(next(self.steps))


class WikiTest(unittest.TestCase):
    def test_write_receipt_contains_only_the_committed_donor_text(self):
        pages = {}
        created = execute(pages, call("create", title="p", body="A old Z"))
        self.assertEqual(created, {"ok": True, "title": "p", "created_body": "A old Z"})
        replaced = execute(pages, call("replace", title="p", old_string="old", new_string="新"))
        self.assertEqual(replaced, {"ok": True, "title": "p", "new_string": "新"})
        self.assertEqual(pages, {"p": "A 新 Z"})
        refused = execute(pages, call("replace", title="p", old_string="old", new_string="ghost"))
        self.assertFalse(refused["ok"])
        self.assertNotIn("new_string", refused)
        self.assertEqual(pages, {"p": "A 新 Z"})

    def test_native_publisher_is_atomic_with_a_successful_tool_receipt(self):
        class Publisher:
            def prepare(self, owner, original, pages, mutations):
                self.seen = owner, original.revision, pages, [json.loads(m.receipt) for m in mutations]
                return "b" * 64

        pub = Publisher()
        script = Script([End("tool_calls", (call("create", title="A", body="B"),))], [End("stop")])
        self.assertEqual(list(run(self.store, "ns", make_request(), script, publisher=pub))[-1].reason, "stop")
        self.assertEqual(pub.seen, ("ns", 0, {"A": "B"}, [{"ok": True, "title": "A", "created_body": "B"}]))
        self.assertEqual(self.store.read("ns").model_image, "b" * 64)
        (op,page_key),=self.store.audit("ns",1)
        self.assertEqual(op,"create")
        self.assertEqual(len(page_key),64)
        self.assertEqual(self.store.audit("other",1),())

    def test_failed_native_publication_keeps_wiki_unmodified(self):
        class Publisher:
            def prepare(self, *_):
                raise OSError("filesystem failed")

        script = Script([End("tool_calls", (call("create", title="A", body="B"),))], [End("stop")])
        with self.assertRaisesRegex(ProtocolError, "durably stage"):
            list(run(self.store, "ns", make_request(), script, publisher=Publisher()))
        self.assertEqual((self.store.read("ns").revision, self.store.read("ns").pages), (0, {}))
        self.assertEqual(self.store.audit("ns",1),())

    def setUp(self):
        self.root = self.enterContext(TemporaryDirectory())
        self.store = Store(Path(self.root) / "wiki.db")

    def get(self, script, namespace="a", **kw):
        return list(run(self.store, namespace, make_request(**kw), script))

    def test_persistent_store_reads_current_pages_without_chat_history(self):
        first = Script(["Okay", End("tool_calls", (call("create", title="Project", body="SQLite"),))],
                       [End("stop")])
        self.assertEqual(self.get(first, text="Remember SQLite"), ["Okay", End("stop")])
        self.store = Store(self.store.path)  # fresh connections / service restart equivalent
        second = Script([End("tool_calls", (call("replace", title="Project",
                                                 old_string="SQLite", new_string="Postgres"),))],
                        [End("stop")])
        self.get(second)
        names = [m for m in second.requests[0]["messages"] if m["role"] == "tool"]
        self.assertEqual(json.loads(names[0]["content"])["body"], "SQLite")
        self.assertNotIn("Remember SQLite", encode(second.requests))
        third = Script([End("tool_calls", (call("keep"),))], ["Postgres", End("stop")])
        self.get(third)
        self.assertIn("Postgres", encode(third.requests))
        self.assertNotIn("SQLite", encode(third.requests))
        isolated = Script([End("tool_calls", (call("keep"),))], [End("stop")])
        self.get(isolated, namespace="b")
        self.assertNotIn("Postgres", encode(isolated.requests))
        self.assertEqual(self.store.read("a").revision, 2)
        delete = Script([End("tool_calls", (call("delete", title="Project"),))], [End("stop")])
        self.get(delete)
        self.assertEqual(self.store.read("a").pages, {})

    def test_unmaintained_eos_repair_is_hidden_and_does_not_repeat_answer(self):
        script = Script(["answer", End("stop", usage={"prompt_tokens": 10, "completion_tokens": 2})],
                        [End("tool_calls", (call("keep"),), {"prompt_tokens": 21, "completion_tokens": 9})])
        self.assertEqual(self.get(script), ["answer", End("stop", usage={
            "prompt_tokens": 31, "completion_tokens": 11, "total_tokens": 42,
        })])
        self.assertEqual(script.requests[1]["tool_choice"], "required")
        self.assertEqual({t["function"]["name"] for t in script.requests[1]["tools"]},
                         {"wiki__keep", "wiki__create", "wiki__replace", "wiki__delete"})
        self.assertEqual(self.store.read("a").revision, 0)

    def test_public_tool_is_held_until_wiki_commit(self):
        search = Call("public_1", "search", "{}")
        script = Script([End("tool_calls", (search,))],
                        [End("tool_calls", (call("create", title="A", body="B"),))],
                        [End("tool_calls", (search,))])
        tool = {"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}}
        job = run(self.store, "a", make_request(tools=[tool]), script)
        self.assertEqual(next(job), End("tool_calls", (search,)))
        self.assertEqual(self.store.read("a").pages, {"A": "B"})
        self.assertNotIn("public_1", encode(script.requests[1]))
        self.assertNotIn("search", {t["function"]["name"] for t in script.requests[1]["tools"]})
        self.assertEqual(script.requests[2]["tools"][-1], tool)

    def test_failure_after_mutation_rolls_back(self):
        script = Script([End("tool_calls", (call("create", title="A", body="B"),))], [])
        with self.assertRaises(ProtocolError):
            self.get(script)
        self.assertEqual(self.store.read("a").revision, 0)

    def test_native_markup_split_across_chunks_is_not_disclosed_or_committed(self):
        script = Script([End("tool_calls", (call("create", title="A", body="B"),))],
                        ["answer<tool_", "call><function=wiki__keep>", End("stop")])
        job = run(self.store, "a", make_request(), script)
        self.assertEqual(next(job), "answer")
        with self.assertRaisesRegex(ProtocolError, "unparsed native"):
            next(job)
        self.assertEqual(self.store.read("a").revision, 0)

    def test_cancel_before_commit_rolls_back(self):
        script = Script([End("tool_calls", (call("create", title="A", body="B"),))], ["body", End("stop")])
        g = run(self.store, "a", make_request(), script)
        self.assertEqual(next(g), "body")
        g.close()
        self.assertEqual(self.store.read("a").pages, {})

    def test_stale_writer_cannot_overwrite(self):
        first = self.store.read("a")
        stale = Store(self.store.path).read("a")
        self.store.commit("a", first, {"first": "answer"})
        with self.assertRaises(Conflict):
            self.store.commit("a", stale, {"second": "answer"})
        self.assertEqual(self.store.read("a").pages, {"first": "answer"})

    def test_replace_rejects_overlapping_and_empty_needles_without_mutation(self):
        pages = {"A": "aaa"}
        self.assertFalse(execute(pages, call("replace", title="A", old_string="aa", new_string="X"))["ok"])
        self.assertFalse(execute(pages, call("replace", title="A", old_string="", new_string="X"))["ok"])
        self.assertFalse(execute(pages, Call("x", "wiki__delete", '{"title":"x","title":"A"}'))["ok"])
        self.assertEqual(pages, {"A": "aaa"})

    def test_only_maintenance_normal_empty_completion_and_no_wire_tool(self):
        script = Script([End("tool_calls", (call("keep"),))], [End("stop")])
        self.assertEqual(self.get(script), [End("stop")])

    def test_import_is_atomic_and_preserves_existing_pages(self):
        self.assertEqual(load_pages(self.store, "a", {"old": "fact"}), 1)
        with self.assertRaises(ValueError):
            load_pages(self.store, "a", {"new": "other", "old": "overwritten"})
        snap = self.store.read("a")
        self.assertEqual(snap.pages, {"old": "fact"})
        self.assertEqual(snap.revision, 1)
        self.assertEqual(self.store.read("b").pages, {})

    def test_refuses_reserved_tools(self):
        tool = {"type": "function", "function": {"name": "wiki__keep"}}
        with self.assertRaisesRegex(ValueError, "reserved"):
            self.get(Script(), tools=[tool])

    def test_reports_cache_usage_without_asking_for_an_unsupported_pin(self):
        load_pages(self.store, "a", {"title": "Wiki"})
        meter = {"prompt_tokens": 10, "completion_tokens": 3,
                 "prompt_tokens_details": {"cached_tokens": 8}}
        script = Script([End("tool_calls", (call("keep"),), meter)], [End("stop", usage=meter)])
        items = list(run(self.store, "a", make_request(), script))
        self.assertEqual(items[-1].usage["prompt_tokens_details"], {"cached_tokens": 16})
        for sent in script.requests:
            self.assertNotIn("strata_prefix", sent)
            self.assertEqual(sent["messages"][3]["role"], "tool")
            self.assertEqual(sent["messages"][4]["content"], "what?")

    def test_sse_reading_fragmented_maintenance_call(self):
        data = [
            {"choices": [{"delta": {"reasoning_content": "scratch"}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "abc", "function": {"name": "wiki__keep"}}]}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "{}"}}]}}]},
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
            {"usage": {"prompt_tokens": 12, "completion_tokens": 3}, "choices": []},
        ]
        wire = "".join("data: " + encode(o) + "\r\n\r\n" for o in data).encode()
        with self.assertRaises(ProtocolError):
            list(parse(io.BytesIO(wire)))
        self.assertEqual(list(parse(io.BytesIO(wire + b"data: [DONE]\n\n"))),
                         [End("tool_calls", (Call("abc", "wiki__keep", "{}"),), data[-1]["usage"])])

    def test_native_tool_cut_off_before_maintenance_cannot_complete(self):
        with self.assertRaisesRegex(ProtocolError, "exhausted before Wiki maintenance"):
            self.get(Script(self._cut_off_native_tool()))

    def test_native_tool_cut_off_after_maintenance_is_length_not_a_call(self):
        first = [End("tool_calls", (call("create", title="A", body="B"),))]
        self.assertEqual(self.get(Script(first, self._cut_off_native_tool())),
                         ["answer", End("length")])
        self.assertEqual(self.store.read("a").pages, {"A": "B"})

    def test_unreadable_or_unhidden_native_markup_still_fails(self):
        for reason, chars in (("unreadable", 0), ("cut_off", 9)):
            with self.subTest(reason=reason, chars=chars):
                with self.assertRaisesRegex(ProtocolError, "unparsed native"):
                    list(self._cut_off_native_tool(reason=reason, chars=chars))

    @staticmethod
    def _cut_off_native_tool(reason="cut_off", chars=0):
        frames = [
            {"choices": [{"index": 0, "delta": {"content": "answer"}}]},
            {"choices": [{"index": 0, "delta": {"tool_calls": [
                {"id": "partial", "function": {"name": "wiki__delete", "arguments": "{"}}
            ]}}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
             "usage": {"prompt_tokens": 40, "completion_tokens": 12},
             "strata_unread_tool_markup": {"reason": reason, "chars": chars}},
        ]
        wire = "".join("data: " + encode(f) + "\n\n" for f in frames) + "data: [DONE]\n\n"
        return parse(io.BytesIO(wire.encode()))

    def test_http_stream_done_means_wiki_committed_and_projected(self):
        script = Script(["okay", End("tool_calls", (call("create", title="name", body="秘密"),))],
                        [End("stop")])
        keys = Keys({hashlib.sha256(b"test-token").hexdigest(): "a"})
        server = self.enterContext(Gateway(("127.0.0.1", 0), self.store, keys, script, "qwen4"))
        worker = Thread(target=server.serve_forever)
        worker.start()
        self.addCleanup(worker.join)
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
        body = encode(make_request(stream=True)).encode()
        with self.assertRaises(HTTPError) as err:
            urlopen(Request(url, data=body), timeout=3)
        self.assertEqual(err.exception.code, 401)
        err.exception.close()
        with urlopen(Request(url, data=body, headers={"Authorization": "Bearer test-token"}), timeout=3) as reply:
            wire = reply.read().decode()
        self.assertIn("okay", wire)
        self.assertIn('"finish_reason":"stop"', wire)
        self.assertTrue(wire.endswith("data: [DONE]\n\n"))
        self.assertNotIn("wiki__", wire)
        self.assertNotIn("秘密", wire)
        self.assertEqual(self.store.read("a").pages, {"name": "秘密"})

    def test_http_failure_does_not_emit_done(self):
        script = Script(["okay", End("tool_calls", (call("create", title="name", body="B"),))],
                        [])
        keys = Keys({hashlib.sha256(b"test-token").hexdigest(): "a"})
        server = self.enterContext(Gateway(("127.0.0.1", 0), self.store, keys, script, "qwen4"))
        worker = Thread(target=server.serve_forever)
        worker.start()
        self.addCleanup(worker.join)
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
        req = Request(url, data=encode(make_request(stream=True)).encode(),
                      headers={"Authorization": "Bearer test-token"})
        with urlopen(req, timeout=3) as reply:
            wire = reply.read().decode()
        self.assertIn("wiki_completion_failed", wire)
        self.assertNotIn("[DONE]", wire)
        self.assertEqual(self.store.read("a").revision, 0)


class PageOrderTest(unittest.TestCase):
    def test_authoritative_storage_keeps_creation_order_after_reload(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "wiki.db"
            store = Store(path)
            store.commit("owner", store.read("owner"), {"Zulu": "existing"})
            saved = store.read("owner")
            store.commit("owner", saved, {**saved.pages, "Alpha": "later"})
            self.assertEqual(list(Store(path).read("owner").pages), ["Zulu", "Alpha"])
