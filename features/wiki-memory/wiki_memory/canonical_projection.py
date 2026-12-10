"""One authoritative Jinja projection for native image identity and edit plans."""
from __future__ import annotations

from dataclasses import dataclass

from .loop import schemas, wiki_projection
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


# Fixed Wiki controls are independent of request-supplied schemas and effort.
CONTROL = {"role":"user","content":"Apply the Wiki maintenance operation."}


def canonical_prefix(pages,renderer):
    frames=wiki_projection(pages)+[CONTROL]
    return plan_request_prefix(pages,{"messages":frames,"tools":schemas(),
                                      "reasoning_effort":"none"},renderer)


def request_segment(pages,payload):
    """Split only canonical gateway messages from a dynamic native request."""
    wiki=wiki_projection(pages)
    messages=payload["messages"]
    if list(messages[:len(wiki)])!=wiki or len(messages)<=len(wiki):
        raise ValueError("the request does not preserve the canonical Wiki frames")
    if payload.get("tools")==schemas() and payload.get("reasoning_effort")=="none":
        return payload,False
    # The standalone native renderer will put the actual effort and public
    # signatures in its normal system header after the immutable Wiki prefix.
    # The persistent Wiki itself already carries the internal signatures.
    return {**payload,"messages":messages[len(wiki):]},True


def dynamic_tools(tools):
    """Late native render needs public schemas only; parsing still sees all tools."""
    internal={s["function"]["name"] for s in schemas()}
    return [t for t in tools if (t.get("function") or t).get("name") not in internal]
