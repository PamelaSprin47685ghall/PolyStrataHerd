"""Compare edited-recurrence and edited-attention contributions on one HTTP case."""
import argparse
from contextlib import closing
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

from serve import server as native
from serve.frontend import ChatTemplate

from exact_answer import matches
from wiki_memory.addressed_api import addressed_reader
from wiki_memory.canonical_projection import canonical_prefix
from wiki_memory.loop import Call, append_turn, execute, result_message, schemas, wiki_projection
from wiki_memory.model_image import Images
from wiki_memory.native_image_transport import import_image
from wiki_memory.store import Store


def smoke(args):
    p=args.out.resolve()
    p.mkdir(mode=0o700,parents=True,exist_ok=False)
    tok=native.load_tokenizer(args.tokenizer)
    template=ChatTemplate(args.tokenizer/"chat_template.jinja")

    def service(engine):
        s=native.Service(engine,tok,template,model_name="qwen4",fit_max_tokens=False)
        s.set_family("qwen4")
        return s

    def load(trial):
        snap=Store(trial/"wiki.sqlite").read("smoke")
        repo=Images(trial/"objects","smoke")
        with repo.open(snap.model_image) as f:
            model=json.load(f)["model"]
        pre=canonical_prefix(snap.pages,service(native.MockEngine(tok,[""])))
        image=repo.load(snap.model_image,revision=snap.revision,model=model,token_digest=pre.sha)
        return snap,repo,pre,image

    cold,cd,pre,ci=load(args.cold)
    local,ld,local_pre,li=load(args.local)
    if (tuple(cold.pages.items())!=tuple(local.pages.items()) or pre.ids!=local_pre.ids
            or ci.model!=li.model):
        raise ValueError("the ablations require identical native model and prompt identities")

    messages=[*wiki_projection(cold.pages),{"role":"user","content":
              "Do not change the Wiki. Give only the current Transport smoke and "
              "Project Birch labels, in that order, comma-separated."}]
    keep=Call("post-keep","wiki__keep","{}")
    append_turn(messages,"",[keep])
    messages.append(result_message(keep,execute(cold.pages,keep)))
    m,t,kw=native.openai_to_messages({"messages":messages,"tools":schemas(),"reasoning_effort":"none"})
    ids=service(native.MockEngine(tok,[""])).encode_prompt(m,t,kw)
    assert tuple(ids[:len(pre.ids)])==pre.ids
    flags=["--model",str(args.weights.resolve()),"--serve","--batch","0","--no-draft",
           "--lookup","0","--max-context","4096","--prompt-batch","64","--kv","q8_0",
           "--threads","4","--vram-reserve-mib","1536","--no-graphs"]
    cases={}
    for name,depot,image,foreign,other in (
        ("local-kv-cold-state",ld,li,cd,ci),("cold-kv-local-state",cd,ci,ld,li)):
        with foreign.open(other.recurrent) as state:
            mixed=replace(image,recurrent=depot.put(state))
        with TemporaryDirectory(prefix="mixed-",dir=p) as temp:
            with addressed_reader(args.reader.resolve(),Path(temp),depot,mixed) as env:
                env.update(HERD_MODULES="none",STRATA_GPU_EXPERTS="768",
                           STRATA_KEEP_LEFTOVERS="1",STRATA_OOMD_ROOM="0")
                with closing(native.StrataEngine(str(args.engine.resolve()),flags,env=env,
                                                 log=str(p/(name+".log")))) as engine:
                    import_image(engine,pre.ids)
                    output=[i for i in engine.generate(ids,32,{"temperature":0},Event()) if i is not None]
                    assert engine.last.get("reused")==len(pre.ids)
                    answer=tok.decode(output)
                    cases[name]={"answer":answer,"ok":matches(answer,"emerald-lake-42","silver-harbor-89"),
                                 "native":engine.last}
    print(json.dumps(cases,indent=2),flush=True)
    (p/"report.json").write_text(json.dumps(cases,indent=2))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("engine","weights","tokenizer","reader","cold","local","out"):
        cli.add_argument("--"+name,required=True,type=Path)
    smoke(cli.parse_args())
