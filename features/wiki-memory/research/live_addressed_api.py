"""Smoke addressed reads through the actual Chat Completions gateway."""
import argparse
from contextlib import contextmanager, closing
import hashlib
import json
import os
from pathlib import Path
import subprocess
from threading import Thread
from urllib.request import Request,urlopen

import numpy as np
from serve import server as native
from serve.frontend import ChatTemplate
from tools.gguf_reader import GGUFFile

from checkpoint_smoke import parse
from exact_answer import matches
from qsa_raw_tape import read_tape
from wiki_memory.addressed_api import AddressedAPI
from wiki_memory.addressed_publisher import AddressedPublisher
from wiki_memory.canonical_projection import plan_request_prefix
from wiki_memory.loop import wiki_projection,schemas,ProtocolError
from wiki_memory.model_image import Images,ModelImage,PageData,digest,canonical
from wiki_memory.row_map import Layout,Span
from wiki_memory.server import Gateway
from wiki_memory.store import Store,Keys
from wiki_memory.weight_identity import identity


def smoke(args):
    p=args.out.resolve()
    p.mkdir(mode=0o700,parents=True,exist_ok=False)
    tok=native.load_tokenizer(args.tokenizer)
    template=ChatTemplate(args.tokenizer/"chat_template.jinja")
    def renderer():
        svc=native.Service(native.MockEngine(tok,[""]),tok,template,model_name="qwen4",fit_max_tokens=False)
        svc.set_family("qwen4")
        return svc

    pages={"Project Marigold":"crimson-82","Project Birch":"silver-harbor-89","Archive":"Unrelated archive. "*680}
    text="Do not change the Wiki. Give only the current Project Marigold and Project Birch labels, in that order, comma-separated."
    if args.cold_control:
        pages["Transport smoke"]="emerald-lake-42"
        text=("Do not change the Wiki. Give only the current Transport smoke and "
              "Project Birch labels, in that order, comma-separated.")
    if args.supersede:
        pages["Project Marigold"]="The Project Marigold policy explicitly ALLOWS public admission."
        text=("Do not change the Wiki. For public admission under the Project Marigold policy, "
              "give only ALLOWS or DENIES, then a comma and the Project Birch label.")
    request={"model":"qwen4","messages":[{"role":"user","content":text}],"temperature":0,
             "reasoning_effort":"none","max_completion_tokens":96 if args.resident_context else 196}
    seed=plan_request_prefix(pages,{**request,"messages":wiki_projection(pages)+request["messages"],
                                  "tools":schemas()},renderer())
    n=len(seed.ids)
    if not 2052<n<3775:
        raise ValueError(f"addressed sparse witness outside planned window: {n}")
    weights=identity(args.weights,lambda path:GGUFFile(path).metadata)
    with args.engine.open("rb") as file:
        engine_sha=hashlib.file_digest(file,"sha256").hexdigest()
    model=digest(canonical([weights,engine_sha,"actual-addressed-api-q8"]))
    flags=["--model",str(args.weights.resolve()),"--serve","--batch","0","--no-draft",
           "--lookup","0","--max-context","4096","--prompt-batch","64","--kv","q8_0",
           "--threads","4","--vram-reserve-mib","1536","--no-graphs"]
    runtime=dict(HERD_MODULES="none",STRATA_GPU_EXPERTS="768",STRATA_KEEP_LEFTOVERS="1",
                 STRATA_OOMD_ROOM="0")
    env=dict(os.environ,**runtime,HERD_WIKI_QSA_RAW_TAPE=str(p/"seed.raw"),
             HERD_WIKI_EXPORT_FIRST="0",HERD_WIKI_EXPORT_COUNT=str(n),
             HERD_WIKI_EXPORT_PATH=str(p/"seed.rows"),HERD_WIKI_EXPORT_STATE=str(p/"seed.state"))
    req="GEN 0 prefill=1 "+",".join(map(str,seed.ids))+"\nWIKI_EXPORT_ROWS 1\nWIKI_EXPORT_STATE 1\nQUIT\n"
    with (p/"seed.out").open("x") as out,(p/"seed.log").open("x") as err:
        subprocess.run([str(args.engine.resolve()),*flags],input=req,text=True,stdout=out,stderr=err,
                       env=env,check=True,timeout=240)
    first,=parse((p/"seed.out").read_text())
    assert first["reused"]==0 and first["read"]==n
    with (p/"seed.raw").open("rb") as file:
        raw,_,_=read_tape(file,count=n,layers=range(3,40,4))
    np.save(p/"seed.index.npy",raw,allow_pickle=False)
    tail=raw[:,-(n%4):] if n%4 else None
    depot=Images(p/"objects","smoke")
    def put(path):
        with (p/path).open("rb") as f:
            return depot.put(f)
    shape=PageData(n,put("seed.rows"),put("seed.index.npy"))
    physical=digest(canonical([shape.rows,shape.kv,shape.index]))
    image=ModelImage(Layout((Span(physical,0,n,0),)),{physical:shape},put("seed.state"),
                     seed.sha,model,1,depot.put_bytes(tail.tobytes()) if tail is not None else None)
    db=Store(p/"wiki.sqlite")
    db_image=depot.seal(image)
    db.commit("smoke",db.read("smoke"),pages,model_image=db_image)
    with (p/"token-bytes.hex").open("x") as f:
        for i in range(len(tok.tokens)): f.write(tok.token_bytes(i).hex()+"\n")

    class Engine(native.StrataEngine):
        @staticmethod
        def sampling_keys(sampling,*,hy4=False):
            base=native.StrataEngine.sampling_keys(sampling,hy4=hy4)
            return base+(" wiki_name_gate=1" if sampling.get("_herd_wiki_name_gate") is True else "")

    live_flags=list(flags)
    if args.resident_context:
        live_flags[live_flags.index("--max-context")+1]=str(args.resident_context)

    @contextmanager
    def engine_factory(environ):
        env=dict(environ,**runtime,HERD_WIKI_TOKEN_BYTES=str(p/"token-bytes.hex"))
        log=p/("request-"+str(len(list(p.glob("request-*.log")))+1)+".log")
        with closing(Engine(str(args.engine.resolve()),live_flags,env=env,log=str(log))) as engine:
            if engine.info.get("wiki_name_gate")!=1:
                raise ProtocolError("missing native first-name gate")
            svc=native.Service(engine,tok,template,model_name="qwen4",fit_max_tokens=False)
            svc.set_family("qwen4")
            yield svc

    class ReadOnly:
        def prepare(self,*args):
            raise ProtocolError("writes are intentionally excluded from this read smoke")

    api=AddressedAPI(db,p/"objects",model,renderer,engine_factory,args.reader,scratch=p.parent,
                     resident_context=args.resident_context)
    secret="synthetic-addressed-api-test"
    keys=Keys({digest(secret.encode()):"smoke"})
    publisher=(AddressedPublisher(p/"objects",model,renderer,engine_factory,args.reader,
                                  scratch=p.parent,lock=api.lock) if (args.write or args.supersede) else ReadOnly())
    with Gateway(("127.0.0.1",0),db,keys,api,"qwen4",publisher=publisher) as gw:
        th=Thread(target=gw.serve_forever,daemon=True); th.start()
        try:
            uri="http://127.0.0.1:"+str(gw.server_address[1])+"/v1/chat/completions"
            def send(body):
                wire=Request(uri,data=json.dumps(body).encode(),headers={"Content-Type":"application/json",
                             "Authorization":"Bearer "+secret})
                with urlopen(wire,timeout=420) as response:
                    if not body.get("stream"):
                        return json.load(response)
                    assert response.headers.get_content_type()=="text/event-stream"
                    return [line[6:].strip() for line in response.read().decode().splitlines()
                            if line.startswith("data: ")]
            if args.public_tool:
                tool={"type":"function","function":{"name":"record_label",
                      "description":"Record one explicitly supplied label.",
                      "parameters":{"type":"object","properties":{"label":{"type":"string"}},
                                    "required":["label"],"additionalProperties":False}}}
                frames=send({**request,"messages":[{"role":"user","content":
                    "Do not change the Wiki. Call record_label with the exact label cedar-37."}],
                    "tools":[tool],"tool_choice":{"type":"function","function":{"name":"record_label"}},
                    "stream":True})
                (p/"public-tool.sse").write_text("\n".join(frames)+"\n")
                assert frames[-1]=="[DONE]"
                assert not any("wiki__" in frame for frame in frames)
                choices=[choice for frame in frames[:-1] for choice in json.loads(frame)["choices"]]
                calls=[call for choice in choices for call in choice.get("delta",{}).get("tool_calls",[])]
                assert calls and {call["index"] for call in calls}=={0}
                assert "".join(call.get("function",{}).get("name","") for call in calls)=="record_label"
                assert json.loads("".join(call.get("function",{}).get("arguments","") for call in calls))=={"label":"cedar-37"}
                assert [choice["finish_reason"] for choice in choices if choice.get("finish_reason")]==["tool_calls"]
                assert len(list(p.glob("request-*.log")))==2  # private keep, then public tool
                assert db.read("smoke").revision==1 and not db.audit("smoke",2)
                print("Authenticated native Wiki keep -> public tool: exact arguments, no private SSE frames.")
                return
            if args.write:
                change={**request,"messages":[{"role":"user","content":
                    "Please remember this permanent fact, using the Wiki create tool: "
                    "create the new page Transport smoke with the exact body emerald-lake-42. "
                    "Do not replace any existing page. Reply briefly when done."}]}
                result=send(change)
                (p/"write.json").write_text(json.dumps(result,indent=2))
                current=db.read("smoke")
                assert current.revision==2 and current.model_image!=db_image
                assert current.pages=={**pages,"Transport smoke":"emerald-lake-42"}
                assert len(db.audit("smoke",2))==1
                request={**request,"messages":[{"role":"user","content":
                    "Do not change the Wiki. Give only the current Transport smoke and "
                    "Project Birch labels, in that order, comma-separated."}]}
            if args.supersede:
                original=send(request)
                (p/"positive.json").write_text(json.dumps(original,indent=2))
                assert matches(original["choices"][0]["message"]["content"],"ALLOWS","silver-harbor-89")
                mutations=(
                    ("delete","Delete the Wiki page Project Marigold using wiki__delete. "
                     "Keep all other pages. Do not write anything in its place in this request."),
                    ("create","Use wiki__create to create the Wiki page Project Marigold with this exact body: "
                     "The Project Marigold policy explicitly DENIES public admission. Keep all other pages."),
                )
                for expected,(name,command) in enumerate(mutations,2):
                    reply=send({**request,"messages":[{"role":"user","content":command}]})
                    (p/(name+".json")).write_text(json.dumps(reply,indent=2))
                    snap=Store(p/"wiki.sqlite").read("smoke")
                    assert snap.revision==expected and snap.model_image
                    assert [op for op,_ in db.audit("smoke",expected)]==[name]
                    assert snap.pages["Project Birch"]==pages["Project Birch"]
                    if name=="delete":
                        assert "Project Marigold" not in snap.pages
                    else:
                        assert snap.pages["Project Marigold"]=="The Project Marigold policy explicitly DENIES public admission."
            result=send(request)
        finally:
            gw.shutdown()
            th.join()
    (p/"response.json").write_text(json.dumps(result,indent=2))
    ans=result["choices"][0]["message"]
    target="emerald-lake-42" if (args.write or args.cold_control) else "crimson-82"
    if args.supersede:
        target="DENIES"
    data={"correct":matches(ans["content"],target,"silver-harbor-89"),"result":result}
    print(json.dumps(data,indent=2))
    assert data["correct"] and "tool_calls" not in ans
    assert len(list(p.glob("request-*.log")))>=2  # maintenance then answer
    assert db.read("smoke").revision==(3 if args.supersede else 2 if args.write else 1)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("engine","weights","tokenizer","reader","out"):
        cli.add_argument("--"+name,required=True,type=Path)
    cli.add_argument("--write",action="store_true")
    cli.add_argument("--resident-context",type=int)
    cli.add_argument("--cold-control",action="store_true")
    cli.add_argument("--supersede",action="store_true")
    cli.add_argument("--public-tool",action="store_true")
    args=cli.parse_args()
    if sum((args.write,args.cold_control,args.supersede,args.public_tool))>1:
        cli.error("compare the cold construction and receipt-driven write in separate runs")
    if args.resident_context and (args.write or args.supersede):
        cli.error("the small-window HTTP proof covers the read path only")
    smoke(args)
