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

    def _read_receipt(self, count):
        native = self.engine.last or {}
        read = native.get("prompt_read")
        return read if type(read) is int and 0 <= read <= count else count

    def _put(self, namespace, revision, prefix):
        return self.archives.save(namespace, revision, prefix,
                                  lambda f: self.engine.session_file("save", str(f)))

    def _restore(self, path, length):
        try:
            return self.engine.session_file("restore", str(path))["tokens"] == length
        except (self.refused, OSError):
            return False

    def run(self, namespace, revision, ids, anchor_tokens, cancel, generate, receipt, *, stable_tokens=0, content_addressed=False):
        """Pass generator events through; report cache control separately from generation.

        generate must consume the full rendered prompt on this same engine and
        return its normal HTTP/parser event stream. No suffix-only request is sent.
        """
        if type(revision) is not int or revision < 0:
            raise ValueError("a committed Wiki revision is required")
        with self.lock:
            if (type(anchor_tokens) is not int or not self.min_tokens <= anchor_tokens < len(ids)
                    or cancel.is_set()):
                self.resident = None
                receipt(Replay("bypass"))
                yield from generate()
                return
            prefix = ids[:anchor_tokens]
            # An opt-in content-addressed full prefix can also act as the
            # rollback point of a later append. The exact current token bytes
            # and authenticated owner—not a previous revision hint—select it.
            address_revision = None if content_addressed else revision
            path = self.archives.get(namespace, address_revision, prefix)
            process = getattr(self.engine, "gen", None)
            state = (process, path) if process is not None and path is not None else None
            if state is not None and self.resident == state:
                # The engine validates the common prefix and can retain more
                # than the archived Wiki. Do not evict that live state by
                # re-RESTOREing it. Only native counters attest actual reuse.
                receipt(Replay("resident"))
            elif path is not None:
                self.resident = None
                if self._restore(path, len(prefix)):
                    self.resident = state
                    receipt(Replay("restored", len(prefix)))
                else:
                    receipt(Replay("refused"))
            else:
                # The native state exists after prefill without a generated
                # token. Preserve the accounting: its subsequent RAM reuse is
                # not a hit on earlier work for this request.
                self.resident = None
                read = 0
                anchor_restored = False
                if type(stable_tokens) is int and self.min_tokens <= stable_tokens < len(prefix):
                    stable = prefix[:stable_tokens]
                    anchor = self.archives.get(namespace, None, stable)
                    if anchor is not None:
                        anchor_restored = self._restore(anchor, len(stable))
                    if anchor is None or not anchor_restored:
                        for _ in self.engine.generate(stable, 0, {}, cancel, prefill_only=True):
                            yield None
                        if cancel.is_set():
                            return
                        read += self._read_receipt(len(stable))
                        try:
                            self._put(namespace, None, stable)
                        except (self.refused, OSError, ValueError):
                            pass   # a missing exact anchor never blocks Wiki correctness
                for _ in self.engine.generate(prefix, 0, {}, cancel, prefill_only=True):
                    yield None
                if cancel.is_set():
                    return
                read += self._read_receipt(len(prefix))
                try:
                    saved = self._put(namespace, address_revision, prefix)
                except (self.refused, OSError, ValueError):
                    receipt(Replay("save-refused", len(prefix), read))
                else:
                    if process is not None:
                        self.resident = (process, saved)
                    receipt(Replay("anchor-replayed" if anchor_restored else "saved", len(prefix), read))
            if not cancel.is_set():
                yield from generate()
