"""Opt-in loopback OpenAI Chat Completions gateway for PolyStrata."""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import URLError

from .backend import NativeBackend
from .loop import End, ProtocolError, encode, run, validate
from .store import Conflict, Keys, Store

MAX_BODY = 4 * 1024 * 1024


def final_choice(end, text):
    msg = {"role": "assistant", "content": text if text or not end.calls else None}
    if end.calls:
        msg["tool_calls"] = [c.wire() for c in end.calls]
    return {"index": 0, "message": msg, "finish_reason": end.reason}


class Gateway(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, store, keys, backend, model, *, native_prefix=False):
        super().__init__(address, Handler)
        self.store, self.keys, self.backend, self.model = store, keys, backend, model
        self.native_prefix = native_prefix


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    def log_message(self, fmt, *args):
        # Do not log request paths, Authorization, model text, or backend errors.
        pass

    def send_json(self, status, value):
        raw = encode(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def namespace(self):
        return self.server.keys.resolve(self.headers.get("Authorization", ""))

    def error(self, status, error_type, message):
        self.send_json(status, {"error": {"type": error_type, "message": message}})

    def do_GET(self):
        if self.path != "/v1/models":
            return self.error(404, "not_found", "Not found")
        if self.namespace() is None:
            return self.error(401, "invalid_api_key", "Invalid API key")
        self.send_json(200, {"object": "list", "data": [
            {"id": self.server.model, "object": "model", "created": 0, "owned_by": "local"}
        ]})

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self.error(404, "not_found", "Not found")
        namespace = self.namespace()
        if namespace is None:
            return self.error(401, "invalid_api_key", "Invalid API key")
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BODY:
                raise ValueError("request body must be between 1 byte and 4 MiB")
            req = json.loads(self.rfile.read(length))
            validate(req)
            if req["model"] != self.server.model:
                raise ValueError("unknown model")
        except (ValueError, TimeoutError) as exc:
            return self.error(400, "invalid_request_error", str(exc))
        info = {"id": "chatcmpl-" + uuid.uuid4().hex, "created": int(time.time()),
                "model": req["model"]}
        job = run(self.server.store, namespace, req, self.server.backend,
                  native_prefix=self.server.native_prefix)
        try:
            if req.get("stream"):
                return self.stream(info, req, job)
            text = []
            for item in job:
                if isinstance(item, End):
                    payload = {**info, "object": "chat.completion",
                               "choices": [final_choice(item, "".join(text))]}
                    if item.usage is not None:
                        payload["usage"] = item.usage
                    return self.send_json(200, payload)
                text.append(item)
        except (BrokenPipeError, ConnectionResetError):
            return
        except Conflict:
            return self.error(409, "wiki_conflict", "Wiki changed concurrently; start a fresh request")
        except (ProtocolError, URLError, TimeoutError, ValueError, sqlite3.Error):
            return self.error(502, "wiki_completion_failed", "The Wiki-backed completion did not finish")
        finally:
            job.close()

    def stream(self, info, req, job):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        info = {**info, "object": "chat.completion.chunk"}

        def write(raw):
            self.wfile.write(("data: " + raw + "\n\n").encode())
            self.wfile.flush()

        def chunk(delta, reason=None):
            write(encode({**info, "choices": [{"index": 0, "delta": delta, "finish_reason": reason}]}))

        try:
            chunk({"role": "assistant"})
            for item in job:
                if not isinstance(item, End):
                    chunk({"content": item})
                    continue
                if item.calls:
                    chunk({"tool_calls": [{"index": i, **call.wire()}
                                           for i, call in enumerate(item.calls)]})
                chunk({}, item.reason)
                if req.get("stream_options", {}).get("include_usage") and item.usage is not None:
                    write(encode({**info, "choices": [], "usage": item.usage}))
                write("[DONE]")
                return
        except (ProtocolError, Conflict, URLError, TimeoutError, ValueError, sqlite3.Error):
            # A stream may already contain text. No successful terminal marker on failure.
            write(encode({"error": {"type": "wiki_completion_failed",
                                    "message": "The Wiki-backed completion did not finish"}}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--keys", type=Path, required=True, help="JSON: SHA256(API key) -> memory ID")
    parser.add_argument("--upstream", required=True, help="Local PolyStrata OpenAI base URL ending in /v1")
    parser.add_argument("--model", required=True, help="Model ID as served by PolyStrata")
    parser.add_argument("--port", type=int, default=8488)
    parser.add_argument("--native-prefix", action="store_true",
                        help="opt in to stock prefix reuse; use an isolated engine")
    args = parser.parse_args()
    os.umask(0o077)
    keys = Keys(json.loads(args.keys.read_text()))
    backend = NativeBackend(args.upstream, os.environ.get("HERD_WIKI_UPSTREAM_KEY"))
    with Gateway(("127.0.0.1", args.port), Store(args.db), keys, backend, args.model,
                 native_prefix=args.native_prefix) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
