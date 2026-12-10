"""Private true-engine smoke for exact append/delete-tail archive reuse."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

from wiki_memory.import_pages import load_pages
from wiki_memory.store import Store

BASE = "Project Zulu Lantern"
TAIL = "Project Alpha Canary"
KEEP_VALUE = "ember-topaz-93"
NEW_VALUE = "viridian-onyx-46"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("engine", "weights", "tokenizer", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--gpu-experts", type=int, default=768)
    args = parser.parse_args()
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    work = args.out.resolve()
    os.umask(0o077)
    secret = os.urandom(24).hex()
    keys = work / "keys.json"
    keys.write_text(json.dumps({hashlib.sha256(secret.encode()).hexdigest(): "smoke"}))
    db = Store(work / "wiki.db")
    load_pages(db, "smoke", {BASE: f"The access label for Zulu Lantern is {KEEP_VALUE}."})
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}/v1"
    cmd = [sys.executable, "-m", "wiki_memory.native_server", "--db", str(db.path),
           "--keys", str(keys), "--engine", str(args.engine.resolve()), "--weights", str(args.weights.resolve()),
           "--tokenizer", str(args.tokenizer.resolve()), "--archives", str(work/"archives"),
           "--port", str(port), "--context", "4096", "--gpu-experts", str(args.gpu_experts),
           "--min-prefix", "1", "--page-anchors", "--require-name-gate"]
    phases = {}

    def send(path, ask=None):
        data = None if ask is None else json.dumps(
            dict(model="qwen4", reasoning_effort="none", temperature=0, max_tokens=1200,
                 messages=[dict(role="user", content=ask)])).encode()
        with urlopen(Request(url+path, data, {"Authorization": "Bearer "+secret,
                                              "Content-Type": "application/json"}), timeout=130) as reply:
            return json.load(reply)

    @contextmanager
    def server(phase):
        with (work / f"{phase}.service.log").open("w") as log:
            proc = subprocess.Popen(cmd + ["--engine-log", str(work/f"{phase}.engine.log")],
                                    stdout=log, stderr=log)
            try:
                for _ in range(150):
                    if proc.poll() is not None:
                        raise RuntimeError(f"gateway exited {proc.returncode}: {phase}")
                    try:
                        send("/models")
                        break
                    except URLError:
                        time.sleep(1)
                else:
                    raise RuntimeError(f"gateway never started: {phase}")
                phases[phase] = {"process": proc.pid}
                yield
            finally:
                if proc.poll() is None:
                    proc.send_signal(signal.SIGINT)
                    try:
                        proc.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()

    def turn(phase, label, ask):
        res = send("/chat/completions", ask)
        choice, = res["choices"]
        if choice["finish_reason"] != "stop" or not isinstance(choice["message"]["content"], (str, type(None))):
            raise RuntimeError("native Wiki request did not complete")
        answer = choice["message"]["content"] or ""
        phases[phase][label] = dict(answer=answer, usage=res.get("usage"), revision=db.read("smoke").revision)
        (work/"report.json").write_text(json.dumps(phases, indent=2))
        return answer

    ask_tail = "What is the exact access label for Alpha Canary in the Wiki? Return only the label or UNKNOWN."
    ask_base = "What is the exact access label for Zulu Lantern in the Wiki? Return only the label or UNKNOWN."
    with server("initial"):
        assert KEEP_VALUE in turn("initial", "keep", ask_base)
        turn("initial", "create", f"Create a persistent Wiki page titled '{TAIL}'. "
             f"Store this exact fact: The access label for Alpha Canary is {NEW_VALUE}.")
        assert list(db.read("smoke").pages) == [BASE, TAIL]
        assert NEW_VALUE in db.read("smoke").pages[TAIL]
    with server("appended"):
        assert NEW_VALUE in turn("appended", "recall", ask_tail)
        turn("appended", "delete", f"Forget Alpha Canary. Delete its Wiki page '{TAIL}' and leave all others in place.")
        assert list(db.read("smoke").pages) == [BASE]
    with server("removed"):
        text = turn("removed", "absent", ask_tail)
        assert "UNKNOWN" in text.upper() and NEW_VALUE not in text
        assert KEEP_VALUE in turn("removed", "keep", ask_base)
        assert list(db.read("smoke").pages) == [BASE]
    orig = (work/"initial.engine.log").read_text()
    m = re.search(r"session saved: (\d+) tokens", orig)
    if not m:
        raise RuntimeError("no original archive")
    prefix = int(m[1])
    for name, first_writes in (("appended", True), ("removed", False)):
        log = (work/f"{name}.engine.log").read_text()
        restored = re.search(r"session restored: (\d+) tokens", log)
        first = re.search(r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read.*?, (\d+) generated", log)
        assert restored and first and int(restored[1]) == int(first[2]) == prefix, name
        assert int(first[3]) > 0 and (int(first[4]) == 0) == first_writes, name
        phases[name]["native_first"] = first.groups()
    (work/"report.json").write_text(json.dumps(phases, indent=2))
    print("LIVE_WIKI_EXACT_APPEND_AND_DELETE_RESTART_PASS", work/"report.json", flush=True)


if __name__ == "__main__":
    main()
