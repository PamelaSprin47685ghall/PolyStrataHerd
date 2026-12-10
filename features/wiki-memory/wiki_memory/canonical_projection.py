"""One authoritative Jinja projection for native image identity and edit plans."""
from __future__ import annotations

from dataclasses import dataclass

from .loop import wiki_projection
from .model_image import canonical, digest


@dataclass(frozen=True)
class Prefix:
    ids: tuple[int,...]
    # End offsets in the actual final tokenization, not guessed at JSON or
    # textual boundaries. No two pages are allowed to own the same row.
    controls: int
    pages: tuple[tuple[str,int,int],...]

    @property
    def sha(self):
        return digest(canonical(self.ids))


def plan_prefix(pages, messages, tools, kwargs, token_ids, service, *, normalized=None):
    """Check all page ends against the rendered request and native tokenizer."""
    limit=1 if not pages else 2
    expected=wiki_projection(pages)
    if list(messages[:len(expected)]) != expected or len(messages)<=len(expected):
        raise ValueError("request does not begin with the canonical Wiki projection")
    native = messages if normalized is None else normalized
    if len(native)!=len(messages):
        raise ValueError("renderer changed Wiki message count before boundary resolution")
    def boundary(count):
        result=service.resolve_prefix({"messages":count},native,tools,kwargs,token_ids)
        n=result.get("tokens")
        if type(n) is not int or not 0<n<len(token_ids):
            raise ValueError("the native tokenizer provided no Wiki boundary")
        return n
    controls=boundary(limit)
    start=controls
    spans=[]
    for j,title in enumerate(pages,1):
        end=boundary(limit+2*j)
        if end<=start:
            raise ValueError("native Wiki page has no monotonic token interval")
        spans.append((title,start,end))
        start=end
    return Prefix(tuple(token_ids[:start]),controls,tuple(spans))

def plan_request_prefix(pages,payload,service):
    """Use the same pinned OpenAI-to-Jinja normalization as live generation."""
    from serve.frontend import openai_to_messages
    messages,tools,kwargs=openai_to_messages(payload)
    ids=service.encode_prompt(messages,tools,kwargs,store=False)
    return plan_prefix(pages,payload["messages"],tools,kwargs,ids,service,normalized=messages)
