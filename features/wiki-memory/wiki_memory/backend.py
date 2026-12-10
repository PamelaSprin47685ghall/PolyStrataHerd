"""Consume the pinned upstream server's OpenAI SSE, never forwarding credentials."""
from __future__ import annotations

import json
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from .loop import Call, End, ProtocolError, encode


class _RejectRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def chunks(stream):
    data = []
    size = 0
    while line := stream.readline(1024 * 1024 + 1):
        if len(line) > 1024 * 1024:
            raise ProtocolError("oversized upstream SSE line")
        line = line.rstrip(b"\r\n")
        if not line:
            if data:
                yield b"\n".join(data)
                data.clear()
                size = 0
        elif line.startswith(b"data:"):
            value = line[5:].removeprefix(b" ")
            size += len(value)
            if size > 1024 * 1024:
                raise ProtocolError("oversized upstream SSE frame")
            data.append(value)
    if data:
        raise ProtocolError("unclosed upstream SSE frame")


def parse(stream):
    yield from parse_frames(chunks(stream))


def parse_frames(frames):
    pending = {}
    reason = None
    usage = None
    for raw in frames:
        if raw == b"[DONE]":
            if reason not in ("stop", "tool_calls", "length"):
                raise ProtocolError("missing or unsupported upstream finish_reason")
            if reason == "tool_calls" and not pending:
                raise ProtocolError("upstream omitted tool call data")
            if reason == "stop" and pending:
                raise ProtocolError("upstream stopped with an incomplete tool call")
            calls = []
            if reason == "tool_calls":
                for i in sorted(pending):
                    id_, name, args = pending[i]
                    if not id_ or not name:
                        raise ProtocolError("upstream omitted tool call ID or name")
                    calls.append(Call(id_, name, args))
                if len({c.id for c in calls}) != len(calls):
                    raise ProtocolError("upstream reused a tool call ID")
            yield End(reason, tuple(calls), usage)
            return
        obj = json.loads(raw)
        if not isinstance(obj, dict) or obj.get("error"):
            raise ProtocolError("upstream reported a generation error")
        markup = obj.get("strata_unread_tool_markup")
        if markup:
            # The pinned renderer reports an unfinished native call with
            # chars=0 only if it withheld the raw markup. A generation limit
            # does not make that call executable; discard its pending deltas.
            if (markup != {"reason": "cut_off", "chars": 0}
                    or obj.get("choices") != [{"index": 0, "delta": {},
                                               "finish_reason": "length"}]):
                raise ProtocolError("upstream emitted unparsed native tool markup")
            pending.clear()
        if isinstance(obj.get("usage"), dict) and all(
            type(obj["usage"].get(k)) is int and obj["usage"][k] >= 0
            for k in ("prompt_tokens", "completion_tokens")
        ):
            usage = obj["usage"]
        for choice in obj.get("choices", []):
            if reason is not None or choice.get("index", 0) != 0:
                raise ProtocolError("unexpected upstream choice")
            delta = choice.get("delta") or {}
            if isinstance(delta.get("content"), str) and delta["content"]:
                yield delta["content"]
            for item in delta.get("tool_calls", []):
                i = item.get("index", 0)
                if type(i) is not int or not 0 <= i < 32 or item.get("type", "function") != "function":
                    raise ProtocolError("invalid upstream tool delta")
                call = pending.setdefault(i, ["", "", ""])
                f = item.get("function") or {}
                for index, value in enumerate((item.get("id"), f.get("name"), f.get("arguments"))):
                    if value is not None:
                        if not isinstance(value, str):
                            raise ProtocolError("invalid upstream tool component")
                        call[index] += value
                        if len(call[index]) > 1024 * 1024:
                            raise ProtocolError("upstream tool component too long")
            reason = choice.get("finish_reason")
    raise ProtocolError("upstream disconnected before [DONE]")


class NativeBackend:
    def __init__(self, base_url, key=None, timeout=300):
        from urllib.parse import urlparse
        endpoint = urlparse(base_url)
        if (
            endpoint.scheme not in ("http", "https") or not endpoint.hostname
            or endpoint.username or endpoint.password or endpoint.query or endpoint.fragment
        ):
            raise ValueError("invalid backend URL")
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.key = key
        self.timeout = timeout
        self.opener = build_opener(ProxyHandler({}), _RejectRedirect())

    def __call__(self, payload):
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
        if self.key:
            headers["Authorization"] = "Bearer " + self.key
        body = {**payload, "stream": True, "stream_options": {"include_usage": True}}
        request = Request(self.url, data=encode(body).encode(), headers=headers)
        with self.opener.open(request, timeout=self.timeout) as response:
            yield from parse(response)
