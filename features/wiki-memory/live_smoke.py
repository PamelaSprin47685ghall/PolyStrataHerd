"""Run a bounded real Qwen4 memory smoke against an already-running server."""
import argparse
import os
import secrets
from pathlib import Path
from tempfile import TemporaryDirectory

from wiki_memory.backend import NativeBackend
from wiki_memory.import_pages import load_pages
from wiki_memory.loop import End, run
from wiki_memory.store import Store


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", required=True)
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--effort", default="low")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--start-at-replace", action="store_true")
    args = parser.parse_args()
    base = NativeBackend(args.upstream, os.environ.get("HERD_WIKI_UPSTREAM_KEY"), timeout=90)
    older, newer = (f"cobalt-{secrets.token_hex(4)}" for _ in range(2))
    marker = "Herd-" + secrets.token_hex(6)
    with TemporaryDirectory() as d:
        db = Path(d) / "wiki.db"

        def turn(name, text, key="writer"):
            observed = []
            def backend(payload):
                for event in base(payload):
                    if isinstance(event, End):
                        observed.append((event.reason, [c.name for c in event.calls]))
                    yield event
            print("start", name, flush=True)
            events = list(run(Store(db), key, {
                "model": args.model, "messages": [{"role": "user", "content": text}],
                "reasoning_effort": args.effort, "max_tokens": args.max_tokens,
            }, backend))
            end = events[-1]
            answer = "".join(e for e in events[:-1] if isinstance(e, str))
            print(name, end.reason, observed, {"answer": answer, "usage": end.usage}, flush=True)
            assert end.reason == "stop" and not end.calls
            return answer

        ask = f"What is the access label for the fictional project {marker}? Return the exact label or UNKNOWN."
        if args.start_at_replace:
            load_pages(Store(db), "writer", {f"Project {marker}": f"Access label: {older}"})
        else:
            turn("create", f"Please remember in your persistent Wiki: fictional project {marker} has access label {older}.")
            assert older in "\n".join(Store(db).read("writer").pages.values()), "model did not store the value"
            assert older in turn("recall", ask), "fresh chat did not recall initial value"
        turn("replace", f"Update your Wiki: the fictional project {marker} access label is now {newer}. Replace the obsolete label.")
        values = "\n".join(Store(db).read("writer").pages.values())
        assert newer in values and older not in values, "canonical Wiki still contains the obsolete value"
        before = Store(db).read("writer").pages
        got = turn("recall-new", ask)
        assert newer in got and older not in got, "fresh chat did not recall the replacement"
        assert Store(db).read("writer").pages == before, "recall mutated the Wiki"
        got = turn("different-key", ask, key="other")
        assert newer not in got and older not in got and "UNKNOWN" in got.upper(), "unexpected cross-key answer"
        assert Store(db).read("other").pages == {}, "unknown query created Wiki content"
        turn("delete", f"Forget fictional project {marker} completely. Remove its page from your persistent Wiki.")
        before = Store(db).read("writer").pages
        assert marker not in str(before), "the Wiki still contains the deleted project"
        got = turn("after-delete", ask)
        assert newer not in got and older not in got and "UNKNOWN" in got.upper(), "deleted value reappeared"
        assert Store(db).read("writer").pages == before, "recall after deletion mutated the Wiki"
    print("LIVE_WIKI_SMOKE_PASS", flush=True)


if __name__ == "__main__":
    main()
