"""Drive real single-slot SAVE/RESTORE on a verified, rendered Wiki prefix."""
from __future__ import annotations

from dataclasses import dataclass
from threading import RLock


@dataclass(frozen=True)
class Replay:
    status: str
    prefix_tokens: int = 0
    prefill_read: int = 0


class CheckpointEngine:
    """Owned by one trusted service. Serialize control + generation end to end.

    The caller obtains anchor_tokens from the final native renderer, never
    from a client-supplied count. Only the canonical committed Wiki projection
    may be in that prefix, not any user messages or model-generated text.
    """

    def __init__(self, engine, archives, refused, *, min_tokens=256):
        if getattr(engine, "batch", None) != 0 or not getattr(engine, "disk_sessions", False):
            raise ValueError("the checkpoint route needs a native single-slot disk-session engine")
        if type(min_tokens) is not int or min_tokens < 1:
            raise ValueError("invalid minimum prefix length")
        self.engine = engine
        self.archives = archives
        self.refused = refused
        self.min_tokens = min_tokens
        self.lock = RLock()
        self.resident = None

    def run(self, namespace, revision, ids, anchor_tokens, cancel, generate, receipt):
        """Pass generator events through; report cache control separately from generation.

        generate must consume the full rendered prompt on this same engine and
        return its normal HTTP/parser event stream. No suffix-only request is sent.
        """
        with self.lock:
            if (type(anchor_tokens) is not int or not self.min_tokens <= anchor_tokens < len(ids)
                    or cancel.is_set()):
                self.resident = None
                receipt(Replay("bypass"))
                yield from generate()
                return
            prefix = ids[:anchor_tokens]
            path = self.archives.get(namespace, revision, prefix)
            process = getattr(self.engine, "gen", None)
            state = (process, path) if process is not None and path is not None else None
            if state is not None and self.resident == state:
                # The engine validates the common prefix and can retain more
                # than the archived Wiki. Do not evict that live state by
                # re-RESTOREing it. Only native counters attest actual reuse.
                receipt(Replay("resident"))
            elif path is not None:
                self.resident = None
                try:
                    restored = self.engine.session_file("restore", str(path))
                    if restored["tokens"] == len(prefix):
                        self.resident = state
                        receipt(Replay("restored", len(prefix)))
                    else:
                        receipt(Replay("refused"))
                except (self.refused, OSError):
                    receipt(Replay("refused"))
            else:
                # The native state exists after prefill without a generated
                # token. Preserve the accounting: its subsequent RAM reuse is
                # not a hit on earlier work for this request.
                self.resident = None
                for _ in self.engine.generate(prefix, 0, {}, cancel, prefill_only=True):
                    yield None
                if cancel.is_set():
                    return
                native = self.engine.last or {}
                read = native.get("prompt_read")
                if type(read) is not int or not 0 <= read <= len(prefix):
                    read = len(prefix)
                try:
                    saved = self.archives.save(namespace, revision, prefix,
                                       lambda f: self.engine.session_file("save", str(f)))
                except (self.refused, OSError, ValueError):
                    receipt(Replay("save-refused", len(prefix), read))
                else:
                    if process is not None:
                        self.resident = (process, saved)
                    receipt(Replay("saved", len(prefix), read))
            if not cancel.is_set():
                yield from generate()
