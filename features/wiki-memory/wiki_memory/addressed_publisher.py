"""Stage native revisions from authenticated Wiki mutation receipts."""
from pathlib import Path
from threading import RLock

from .addressed_write import advance
from .canonical_projection import plan_request_prefix
from .image_publish import stage_revision
from .loop import Call, ProtocolError, append_turn, encode, execute, result_message, schemas, wiki_projection
from .model_image import Images
from .mutation_plan import plan, verify_receipts


CONTROL = {"role":"user","content":"Apply the Wiki maintenance operation."}


def canonical_prefix(pages, renderer):
    frames=wiki_projection(pages)+[CONTROL]
    return plan_request_prefix(pages,{"messages":frames,"tools":schemas(),
                                      "reasoning_effort":"none"},renderer)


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

    _,_,_,receipt=render()
    floor=len(before.ids)
    if receipt[:floor]!=before.ids:
        raise ValueError("the maintenance receipt did not preserve the Wiki prefix")
    changed=after.ids[change.first:change.new_end] if change else ()
    donors=[]
    if changed:
        read=Call("wiki-staged-read","wiki__read",encode({"title":step.title}))
        result=execute(new,read)
        if not result["ok"]:
            raise ValueError("removed Wiki page has no donor for changed native seam")
        begin=len(frames)
        append_turn(frames,"",[read])
        frames.append(result_message(read,result))
        m,t,kw,extended=render()
        if extended[:floor]!=before.ids:
            raise ValueError("the maintenance donor did not preserve the Wiki prefix")
        # Give the first Wiki page's primer its own provenanced donor span.
        n=after.controls-change.first if not old else 0
        if n>0:
            if extended[floor:floor+n]!=changed[:n]:
                raise ValueError("the new Wiki primer needs local seam repair")
            donors.append((0,n))
            changed=changed[n:]
        # Use the pinned renderer's prior message boundary, not the LCP with
        # a generation prompt, which can eat half the next assistant header.
        first=renderer.resolve_prefix({"messages":begin},m,t,kw,list(extended)).get("tokens")
        if type(first) is not int or first<floor:
            raise ValueError("missing native read donor boundary")
        if changed:
            starts=[i for i in range(first,len(extended)-len(changed)+1)
                    if extended[i:i+len(changed)]==changed]
            if len(starts)!=1:
                raise ValueError("the native donor needs byte-anchored local seam repair")
            donors.append((starts[0]-floor,len(changed)))
        receipt=extended
    return after,receipt,change,tuple(donors)



class AddressedPublisher:
    """Build a private staged image. Only the gateway owns the SQLite CAS."""

    def __init__(self,objects,model,renderer_factory,engine_factory,reader,*,scratch=None,lock=None):
        self.objects=Path(objects)
        self.model=model
        self.renderer_factory=renderer_factory
        self.engine_factory=engine_factory
        self.reader=Path(reader).resolve(strict=True)
        self.scratch=scratch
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
                    after,receipt,edit,donor=render_revision(mutation,renderer,prefix)
                    result=advance(depot,image,prefix.ids,receipt,self.reader,self.engine_factory,
                                   scratch=self.scratch)
                    pages=dict(image.pages)
                    spans=tuple(result.donor.sub(i,i+n) for i,n in donor)
                    if spans:
                        pages[result.donor.artifact]=result.page
                    layout=image.layout if edit is None else edit.apply(image.layout,spans)
                    pointer=stage_revision(depot,layout,pages,result.state,after,self.model,
                                           revision,ratio=result.ratio,layers=result.layers,width=result.width)
                    image=depot.load(pointer,revision=revision,model=self.model,token_digest=after.sha)
                    prefix=after
                return pointer
        except (OSError,ValueError,EngineDied,EngineStarting,EngineStuck) as exc:
            raise ProtocolError("native Wiki mutation could not be staged") from exc
