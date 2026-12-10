"""In-process native frontend adapter for the private Wiki gateway."""
from __future__ import annotations

from contextlib import closing
from threading import Event

from .backend import parse_frames
from .loop import ProtocolError, encode
from .native_checkpoint import Replay


class LocalBackend:
    def __init__(self, service, checkpoints, *, name_gate=False, page_anchors=False):
        if service.engine is not checkpoints.engine:
            raise ValueError("renderer and checkpoint controller must share a native engine")
        self.service = service
        self.checkpoints = checkpoints
        self.name_gate = name_gate
        self.page_anchors = page_anchors

    def wiki_turn(self, payload, namespace, revision, wiki_messages, *, first_maintenance):
        from serve.server import EngineDied, EngineStarting, EngineStuck

        try:
            yield from self._wiki_turn(payload, namespace, revision, wiki_messages, first_maintenance)
        except (EngineDied, EngineStarting, EngineStuck) as exc:
            # Paths and diagnostics from an owned engine are not client output.
            raise ProtocolError("the private native engine did not finish") from exc

    def _wiki_turn(self, payload, namespace, revision, wiki_messages, first_maintenance):
        from serve.server import forced_call, openai_chunks, openai_to_messages

        svc = self.service
        ctl = self.checkpoints
        req = dict(payload)
        if self.name_gate and first_maintenance:
            req["_herd_wiki_name_gate"] = True
        # Match the native HTTP preparation of the subset the Wiki gateway
        # accepts. This path does not accept image/media, MCP, or custom pins.
        if any(isinstance(m.get("content"), list) for m in req["messages"]):
            raise ValueError("checkpointed Wiki requests accept only text messages")
        messages, tools, kwargs = openai_to_messages(req)
        force = svc.force_text(forced_call(req.get("tool_choice"), tools))
        cancel = Event()
        replay = Replay("bypass")

        def report(result):
            nonlocal replay
            replay = result

        with ctl.lock:
            svc.load()
            ids, thinking, max_new = svc.prepare(
                messages, tools, kwargs, req.get("max_tokens"), force=force, req=req, cancel=cancel
            )
            # Do not let caller-controlled message structure or a projection
            # that changed shape silently substitute robot or user history.
            n = stable = 0
            if (wiki_messages and wiki_messages < len(messages)
                    and messages[wiki_messages - 1].get("role") == "tool"):
                n = svc.resolve_prefix({"messages": wiki_messages}, messages, tools,
                                       kwargs, ids).get("tokens", 0)
                # The two messages immediately before the final current page
                # are the factual result and its caller. The earlier messages
                # are canonical, never requester-originated.
                if self.page_anchors and wiki_messages >= 6 and messages[wiki_messages - 3].get("role") == "tool":
                    stable = svc.resolve_prefix({"messages": wiki_messages - 2}, messages, tools,
                                                kwargs, ids).get("tokens", 0)

            def generation():
                yield from svc.run(ids, thinking, tools, max_new, req, cancel,
                                   force=force, declared_only=True)

            controlled = ctl.run(namespace, revision, ids, n, cancel, generation, report,
                                 stable_tokens=stable, content_addressed=self.page_anchors)

            def events():
                with closing(controlled):
                    def run():
                        for item in controlled:
                            yield ("ping", None) if item is None else item

                    with closing(openai_chunks(svc, req, ids, thinking, tools, max_new,
                                                cancel, run=run(), force=force)) as chunks:
                        for chunk in chunks:
                            if chunk is None:
                                continue
                            usage = chunk.get("usage")
                            if usage is not None and replay.prefill_read:
                                detail = usage.get("prompt_tokens_details", {})
                                cached = detail.get("cached_tokens")
                                if type(cached) is int:
                                    chunk = {**chunk, "usage": {**usage, "prompt_tokens_details": {
                                        **detail, "cached_tokens": max(0, cached - replay.prefill_read)
                                    }}}
                            yield encode(chunk).encode()
                    yield b"[DONE]"

            try:
                with closing(events()) as stream:
                    yield from parse_frames(stream)
            finally:
                cancel.set()
