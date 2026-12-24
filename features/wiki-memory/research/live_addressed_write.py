"""Verify the addressed native receipt transport against a previous real API seed."""
import argparse
from contextlib import closing, contextmanager
import json
from pathlib import Path

from serve import server as native
from serve.frontend import ChatTemplate

from wiki_memory.addressed_write import advance
from wiki_memory.canonical_projection import plan_request_prefix
from wiki_memory.image_publish import stage_revision
from wiki_memory.loop import Call, append_turn, encode, execute, result_message, schemas, wiki_projection
from wiki_memory.model_image import Images
from wiki_memory.mutation_plan import plan
from wiki_memory.store import Store


def smoke(args):
    trial=args.seed.resolve(strict=True)
    store=Store(trial/"wiki.sqlite")
    namespace="smoke"
    old=store.read(namespace)
    depot=Images(trial/"objects",namespace)
    with depot.open(old.model_image) as f:
        model=json.load(f)["model"]
    tok=native.load_tokenizer(args.tokenizer)
    template=ChatTemplate(args.tokenizer/"chat_template.jinja")

    def svc(engine):
        s=native.Service(engine,tok,template,model_name="qwen4",fit_max_tokens=False)
        s.set_family("qwen4")
        return s

    renderer=svc(native.MockEngine(tok,[""]))
    inquiry={"role":"user","content":"List the current Wiki facts."}
    draft={"role":"user","content":"Apply the Wiki maintenance operation."}

    def projection(pages):
        return plan_request_prefix(pages,{"messages":wiki_projection(pages)+[inquiry],
                                          "tools":schemas(),"reasoning_effort":"none"},renderer)

    prev=projection(old.pages)
    image=depot.load(old.model_image,revision=old.revision,model=model,token_digest=prev.sha)
    title="Transport smoke"
    pages=dict(old.pages)
    call=Call("mutate","wiki__create",encode({"title":title,"body":"emerald-lake-42"}))
    frames=[*wiki_projection(old.pages),draft]
    append_turn(frames,"",[call])
    frames.append(result_message(call,execute(pages,call)))
    donor=Call("read-new","wiki__read",encode({"title":title}))
    append_turn(frames,"",[donor])
    frames.append(result_message(donor,execute(pages,donor)))
    m,t,kw=native.openai_to_messages({"messages":frames,"tools":schemas(),"reasoning_effort":"none"})
    receipt=tuple(renderer.encode_prompt(m,t,kw,store=False))
    nxt=projection(pages)
    edit=plan(prev,nxt,title,op="create")
    changed=nxt.ids[edit.first:edit.new_end]
    seek=len(prev.ids)
    offsets=[i for i in range(seek,len(receipt)-len(changed)+1)
             if receipt[i:i+len(changed)]==changed]
    if len(offsets)!=1:
        raise ValueError("the explicit read donor does not establish one exact native span")

    flags=["--model",str(args.weights.resolve()),"--serve","--batch","0","--no-draft",
           "--lookup","0","--max-context","4096","--prompt-batch","64","--kv","q8_0",
           "--threads","4","--vram-reserve-mib","1536","--no-graphs"]

    @contextmanager
    def owned(environ):
        env=dict(environ,HERD_MODULES="none",STRATA_GPU_EXPERTS="768",
                 STRATA_KEEP_LEFTOVERS="1",STRATA_OOMD_ROOM="0")
        with closing(native.StrataEngine(str(args.engine.resolve()),flags,env=env,
                                        log=str(args.out/"engine.log"))) as engine:
            yield svc(engine)

    args.out.mkdir(mode=0o700,parents=True,exist_ok=False)
    copy=advance(depot,image,prev.ids,receipt,args.reader.resolve(),owned,scratch=args.out)
    start=offsets[0]-seek
    physical=copy.donor.sub(start,start+len(changed))
    candidate=edit.apply(image.layout,(physical,))
    pointer=stage_revision(depot,candidate,{**image.pages,physical.artifact:copy.page},copy.state,
                           nxt,model,old.revision+1,ratio=copy.ratio,layers=copy.layers,width=copy.width)
    assert depot.load(pointer,revision=old.revision+1,model=model,token_digest=nxt.sha).layout==candidate
    assert store.read(namespace)==old
    print(json.dumps({"base":seek,"advanced":len(receipt)-seek,"inserted":len(changed),
                      "physical_spans":len(candidate.spans),"pointer":pointer}),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("seed","engine","weights","tokenizer","reader","out"):
        cli.add_argument("--"+name,required=True,type=Path)
    smoke(cli.parse_args())
