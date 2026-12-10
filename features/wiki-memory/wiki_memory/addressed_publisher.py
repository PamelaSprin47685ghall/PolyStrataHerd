"""Stage native revisions from authenticated Wiki mutation receipts."""
from pathlib import Path
from threading import RLock

from .addressed_write import advance
from .canonical_projection import CONTROL, canonical_prefix
from .donor_rows import exact_span, rows as donor_rows
from .image_publish import stage_revision
from .loop import Call, ProtocolError, append_turn, encode, execute, result_message, schemas, wiki_projection
from .model_image import Images
from .mutation_plan import plan, verify_receipts


def separate_donor_tail(receipt, extended, boundary, seam=()):
    """Keep the rendered maintenance state separate from synthetic KV donors."""
    if (type(boundary) is not int or not 0 < boundary < len(extended)
            or boundary > len(receipt) or extended[:boundary] != receipt[:boundary]):
        raise ValueError("the donor render changed the maintenance receipt")
    return extended[:boundary], (*extended[boundary:], *seam)


def render_revision(step, renderer, before=None):
    """Render the receipt followed by a real read of the edited page, if needed."""
    from serve.frontend import openai_to_messages

    old,new=dict(step.before),dict(step.after)
    before=before or canonical_prefix(old,renderer)
    after=canonical_prefix(new,renderer)
    change=(plan(before,after,step.title,op=step.operation)
            if before.ids!=after.ids else None)
    primer=wiki_projection(new)[1] if not old and new else CONTROL
    frames=wiki_projection(old)+[primer]
    append_turn(frames,"",[step.call])
    frames.append({"role":"tool","tool_call_id":step.call.id,"name":step.call.name,
                   "content":step.receipt})

    def render():
        m,t,kw=openai_to_messages({"messages":frames,"tools":schemas(),"reasoning_effort":"none"})
        return m,t,kw,tuple(renderer.encode_prompt(m,t,kw,store=False))

    m,t,kw,receipt=render()
    floor=len(before.ids)
    if receipt[:floor]!=before.ids:
        raise ValueError("the maintenance receipt did not preserve the Wiki prefix")
    changed=after.ids[change.first:change.new_end] if change else ()
    donors=[]
    repair=()
    if changed:
        if step.operation=="replace":
            # Use the actual successful receipt when it represents the target
            # IDs exactly. Synthetic reads are only a donor fallback, not an
            # extra source of authority and never part of the committed state.
            result_start=renderer.resolve_prefix(
                {"messages":len(frames)-1},m,t,kw,list(receipt)).get("tokens")
            if type(result_start) is int:
                direct=exact_span(changed,receipt,result_start,floor)
                if direct is not None:
                    return after,receipt,change,(direct,),()
        read=Call("wiki-staged-read","wiki__read",encode({"title":step.title}))
        result=execute(new,read)
        if not result["ok"]:
            # Deletions can change a subword at a retained page's boundary.
            # Encode only that verified seam; there is no deleted-page donor.
            if len(changed)>2:
                raise ValueError("deletion changed more than its tokenizer boundary")
            return after,receipt,change,((len(receipt)-floor,len(changed)),),changed
        begin=len(frames)
        append_turn(frames,"",[read])
        frames.append(result_message(read,result))
        m,t,kw,extended=render()
        if extended[:floor]!=before.ids:
            raise ValueError("the maintenance donor did not preserve the Wiki prefix")
        # Give the first Wiki page's primer its own provenanced donor span.
        n=max(0,after.controls-change.first) if not old else 0
        if n>0:
            if extended[floor:floor+n]!=changed[:n]:
                raise ValueError("the new Wiki primer needs local seam repair")
            donors.append((0,n))
        # Use the pinned renderer's prior message boundary, not the LCP with
        # a generation prompt, which can eat half the next assistant header.
        first=renderer.resolve_prefix({"messages":begin},m,t,kw,list(extended)).get("tokens")
        if type(first) is not int or first<floor:
            raise ValueError("missing native read donor boundary")
        _,page_start,page_end=next(p for p in after.pages if p[0]==step.title)
        spans,repair=donor_rows(after.ids,(change.first+n,change.new_end),
                                extended,(first,len(extended)),floor,
                                payload=((page_start,page_end),encode(result).encode()),
                                token_bytes=renderer.tok.token_bytes)
        donors.extend(spans)
        # The added read exists only to compute matching attention rows. A
        # canonical mutation must not advance committed GDN through that read.
        receipt,repair=separate_donor_tail(receipt,extended,first,repair)
    return after,receipt,change,tuple(donors),repair



class AddressedPublisher:
    """Build a private staged image. Only the gateway owns the SQLite CAS."""

    def __init__(self,objects,model,renderer_factory,engine_factory,reader,*,scratch=None,lock=None,resident_context=None):
        self.objects=Path(objects)
        self.model=model
        self.renderer_factory=renderer_factory
        self.engine_factory=engine_factory
        self.reader=Path(reader).resolve(strict=True)
        self.scratch=scratch
        self.resident_context=resident_context
        self.lock=lock if lock is not None else RLock()

    def prepare(self,namespace,original,expected,receipts):
        from serve.server import EngineDied,EngineStarting,EngineStuck

        try:
            with self.lock:
                steps=verify_receipts(original.pages,expected,receipts)
                if not steps or original.model_image is None:
                    raise ProtocolError("Wiki native initialization is required before publication")
                renderer=self.renderer_factory()
                prefix=canonical_prefix(original.pages,renderer)
                depot=Images(self.objects,namespace)
                image=depot.load(original.model_image,revision=original.revision,
                                 model=self.model,token_digest=prefix.sha)
                revision=original.revision+1
                for mutation in steps:
                    after,receipt,edit,donor,repair=render_revision(mutation,renderer,prefix)
                    result=advance(depot,image,prefix.ids,receipt,self.reader,self.engine_factory,
                                   repair=repair,scratch=self.scratch,resident_context=self.resident_context)
                    pages=dict(image.pages)
                    spans=tuple(result.donor.sub(i,i+n) for i,n in donor)
                    if spans:
                        pages[result.donor.artifact]=result.page
                    if (mutation.operation=="create" and edit is not None
                            and edit.first==len(prefix.ids)
                            and edit.new_repair_end==len(after.ids)):
                        # A canonical append can project just the new page
                        # in its actual Wiki context. Do not retain attention
                        # rows contextualized by an extra maintenance prompt
                        # when the exact phase can be computed without replay.
                        # The recurrent state still comes from the actual
                        # maintenance receipt, not from this geometry branch.
                        projection=advance(depot,image,prefix.ids,after.ids,self.reader,
                                           self.engine_factory,scratch=self.scratch,
                                           resident_context=self.resident_context,capture_state=False)
                        if (projection.ratio,projection.layers,projection.width)!=(
                                result.ratio,result.layers,result.width):
                            raise ValueError("the append projection uses different native geometry")
                        spans=(projection.donor,)
                        pages[projection.donor.artifact]=projection.page
                    layout=image.layout if edit is None else edit.apply(image.layout,spans)
                    if result.state is None:
                        raise ValueError("the true Wiki maintenance state was not staged")
                    pointer=stage_revision(depot,layout,pages,result.state,after,self.model,
                                           revision,ratio=result.ratio,layers=result.layers,width=result.width)
                    image=depot.load(pointer,revision=revision,model=self.model,token_digest=after.sha)
                    prefix=after
                return pointer
        except (OSError,ValueError,EngineDied,EngineStarting,EngineStuck) as exc:
            raise ProtocolError("native Wiki mutation could not be staged") from exc
