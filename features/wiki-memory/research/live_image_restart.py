"""Publish a verified real edit witness, then restore it in a fresh engine."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import numpy as np
from qsa_raw_tape import read_tape
from tempfile import TemporaryDirectory

from checkpoint_smoke import parse
from exact_answer import matches
from serve.server import load_tokenizer
from tools.gguf_reader import GGUFFile
from wiki_memory.model_image import Images,ModelImage,PageData,digest,canonical
from wiki_memory.row_map import Layout,Span
from wiki_memory.store import Store
from wiki_memory.weight_identity import identity


def tokens_digest(tokens):
    return digest(canonical(tokens))


def file_digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def engine_identity(args):
    token_assets=[[str(p.relative_to(args.tokenizer)),file_digest(p)]
                  for p in sorted(args.tokenizer.rglob("*")) if p.is_file()]
    return digest(canonical([file_digest(args.engine),
                             identity(args.weights,lambda p:GGUFFile(p).metadata),
                             token_assets,"single-text-q8-0-v1"]))


def stage(args,db,depot,fixture,model):
    source=json.loads((args.fixture/"report.json").read_text())
    if not source["selection"]["edited_selected"] or not source["updated_recurrence"]["correct"]:
        raise ValueError("the source is not the verified sparse edit witness")
    def put(filename):
        with (args.fixture/filename).open("rb") as f:
            return depot.put(f)
    # This first native restart witness persists the actual edited packed slab.
    # Split into a physical page layout only after read-side address mapping is
    # implemented; do not pretend this witness avoids staging a contiguous slab.
    n=fixture["end"]
    if args.addressed:
        count=len(fixture["receipt"])
        with (args.fixture/"raw.bin").open("rb") as file:
            raw,_,_=read_tape(file,count=count,layers=range(3,40,4))
        with TemporaryDirectory(prefix="wiki-index-",dir=args.out) as tmp:
            path=Path(tmp)/"raw.npy"
            np.save(path,raw,allow_pickle=False)
            with path.open("rb") as file:
                idx=depot.put(file)
        p=PageData(count,put("rows.bin"),idx)
    else:
        p=PageData(n,put("edited.bin"),put("raw.bin"))
    ident=digest(canonical([p.rows,p.kv,p.index]))
    if args.addressed:
        intervals=((0,fixture["left"]),tuple(fixture["donor"]),(fixture["old_last"],len(fixture["base"])))
        layout=Layout(tuple(Span(ident,lo,hi-lo,lo) for lo,hi in intervals if hi>lo))
    else:
        layout=Layout((Span(ident,0,n,0),))
    if len(layout)!=n:
        raise ValueError("the candidate's logical length disagrees with the verified prefix")
    image=ModelImage(layout,{ident:p},put("evolved.bin"),
                     tokens_digest(fixture["prompt"][:n]),model,1,put("tail.bin"))
    manifest=depot.seal(image)
    db.commit("synthetic",db.read("synthetic"),{"Marigold":fixture["want"][0],
                                                "Birch":fixture["want"][1]},model_image=manifest)
    print("WIKI_IMAGE_COMMITTED",manifest,flush=True)


def restore(args,db,depot,fixture,model):
    n=fixture["end"]
    tokens=fixture["prompt"]
    local=n
    if args.resident_context:
        local=16+n%4
        if n<=args.resident_context or local+len(tokens)-n+24>=args.resident_context:
            raise ValueError("invalid resident-context proof shape")
    snapshot=db.read("synthetic")
    if snapshot.pages!={"Marigold":fixture["want"][0],"Birch":fixture["want"][1]}:
        raise ValueError("Wiki content does not match fixture")
    image=depot.load(snapshot.model_image,revision=snapshot.revision,model=model,
                     token_digest=tokens_digest(tokens[:n]))
    spans=image.layout.spans
    if not args.addressed and (len(spans)!=1 or spans[0].first!=0 or spans[0].count!=n or spans[0].rope!=0):
        raise ValueError("restart witness expected a single candidate slab")
    with TemporaryDirectory(prefix="wiki-import-",dir=args.out) as tmp:
        tmp=Path(tmp)
        def bind(sha,name):
            # load() independently verifies the contents; hand the native
            # process a private read-only link while this run retains it.
            obj=tmp/name
            with depot.open(sha):
                os.link(depot.root/sha,obj,follow_symlinks=False)
            return str(obj)
        p=image.pages[spans[0].artifact]
        env=dict(os.environ,HERD_MODULES="none",STRATA_GPU_EXPERTS="768",STRATA_KEEP_LEFTOVERS="1",
                 STRATA_OOMD_ROOM="0",HERD_WIKI_IMPORT_ROWS="not-staged" if args.addressed else bind(p.kv,"rows"),
                 HERD_WIKI_IMPORT_STATE=bind(image.recurrent,"state"),
                 HERD_WIKI_IMPORT_TAIL=bind(image.raw_tail,"tail"))
        if args.addressed:
            if len(image.pages)!=1:
                raise ValueError("the witness has one physical archive with three live spans")
            env.update(HERD_WIKI_ADDRESSED_DIR=str(tmp),
                       HERD_WIKI_ADDRESSED_WORKER=str(Path(__file__).with_name("addressed_qsa_worker.py").resolve()))
            (tmp/"addressed.json").write_text(json.dumps({
                "physical_id":spans[0].artifact,"prefix_tokens":n,"resident_prefix_tokens":local,
                "layout":image.layout.manifest(),
                "native_rows":bind(p.kv,"source.rows"),"qsa_raw":bind(p.index,"raw-index.npy"),
                "edited":[fixture["left"],fixture["new_last"]],"retained":fixture["retained"],
            }))
        cli=[str(args.engine.resolve()),"--model",str(args.weights.resolve()),"--serve",
             "--batch","0","--no-draft","--lookup","0","--max-context",str(args.resident_context or 4096),
             "--prompt-batch","64","--kv","q8_0","--threads","4","--vram-reserve-mib","1536","--no-graphs"]
        req="WIKI_IMPORT_IMAGE "+",".join(map(str,tokens[n-local:n]))+"\n"
        req+="GEN 24 temperature=0 top_k=1 "+",".join(map(str,tokens[n-local:]))+"\nQUIT\n"
        worker = None
        try:
            if args.daemon:
                socket=tmp/"reader.sock"
                program=Path(__file__).with_name("addressed_qsa_daemon.py").resolve()
                with (args.out/"daemon.log").open("x") as diag:
                    worker=subprocess.Popen([str(program),str(tmp)],env=env,stdout=diag,stderr=diag)
                deadline=time.monotonic()+10
                while not socket.is_socket():
                    if worker.poll() is not None or time.monotonic()>=deadline:
                        raise RuntimeError("private addressed daemon did not start")
                    time.sleep(.025)
                env["HERD_WIKI_ADDRESSED_SOCKET"]=str(socket)
            with (args.out/"fresh.out").open("x") as out,(args.out/"fresh.log").open("x") as err:
                subprocess.run(cli,input=req,text=True,stdout=out,stderr=err,env=env,check=True,timeout=480)
        finally:
            if worker is not None:
                worker.terminate()
                try:
                    worker.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    worker.kill()
                    worker.wait()
        if args.addressed:
            import shutil
            trace=tmp/"lookup.jsonl"
            if trace.exists():
                shutil.copyfile(trace,args.out/"lookup.jsonl")
    stdout=(args.out/"fresh.out").read_text()
    if not any(row.startswith(f"WIKI_IMAGE_IMPORTED {local} ") for row in stdout.splitlines()):
        raise RuntimeError("no fresh native image import")
    result,=parse(stdout)
    result["text"]=load_tokenizer(args.tokenizer).decode(result["tokens"])
    result["correct"]=matches(result["text"],*fixture["want"])
    result["manifest"]=snapshot.model_image
    if args.addressed:
        data=[json.loads(line) for line in (args.out/"lookup.jsonl").read_text().splitlines()]
        final=[r for r in data if r["position"]==len(tokens)-1 and r["layer"]==3]
        if (len(final)!=1 or final[0]["selected_rows"]>=len(tokens)
                or len(final[0]["physical_rows_by_fact"][0])!=fixture["new_last"]-fixture["left"]):
            raise ValueError("final addressed sparse selection did not fetch the complete edited span")
        result["selection"]=final[0]
        result["native_initial_kv_bytes"]=0
        result["addressed_wiki_rows"]=n
        result["configured_native_context"]=args.resident_context or 4096
    (args.out/"fresh.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
    if not result["correct"] or (result["reused"],result["read"])!=(local,len(tokens)-n):
        raise SystemExit(2)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("stage","restore"))
    for name in ("fixture","out","engine","weights","tokenizer"):
        cli.add_argument("--"+name,required=True,type=Path)
    cli.add_argument("--addressed",action="store_true")
    cli.add_argument("--daemon",action="store_true")
    cli.add_argument("--resident-context",type=int)
    args=cli.parse_args()
    if args.resident_context and (not args.addressed or args.resident_context<64):
        cli.error("--resident-context requires --addressed and a window >=64")
    if args.daemon and not args.addressed:
        cli.error("--daemon requires --addressed")
    args.out.mkdir(mode=0o700,parents=True,exist_ok=True)
    file=Store(args.out/"wiki.sqlite")
    depot=Images(args.out/"objects","synthetic")
    fixture=json.loads((args.fixture/"fixture.json").read_text())
    (stage if args.phase=="stage" else restore)(args,file,depot,fixture,engine_identity(args))
