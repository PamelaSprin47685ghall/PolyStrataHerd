"""Publish a verified real edit witness, then restore it in a fresh engine."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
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
    return digest(canonical([file_digest(args.engine),
                             identity(args.weights,lambda p:GGUFFile(p).metadata),
                             file_digest(args.tokenizer/"chat_template.jinja"),
                             "single-text-q8-0-v1"]))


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
    p=PageData(n,put("edited.bin"),put("raw.bin"))
    ident=digest(canonical([p.rows,p.kv,p.index]))
    image=ModelImage(Layout((Span(ident,0,n,0),)),{ident:p},put("evolved.bin"),
                     tokens_digest(fixture["prompt"][:n]),model,1,put("tail.bin"))
    manifest=depot.seal(image)
    db.commit("synthetic",db.read("synthetic"),{"Marigold":fixture["want"][0],
                                                "Birch":fixture["want"][1]},model_image=manifest)
    print("WIKI_IMAGE_COMMITTED",manifest,flush=True)


def restore(args,db,depot,fixture,model):
    n=fixture["end"]
    tokens=fixture["prompt"]
    snapshot=db.read("synthetic")
    if snapshot.pages!={"Marigold":fixture["want"][0],"Birch":fixture["want"][1]}:
        raise ValueError("Wiki content does not match fixture")
    image=depot.load(snapshot.model_image,revision=snapshot.revision,model=model,
                     token_digest=tokens_digest(tokens[:n]))
    spans=image.layout.spans
    if len(spans)!=1 or spans[0].first!=0 or spans[0].count!=n or spans[0].rope!=0:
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
                 STRATA_OOMD_ROOM="0",HERD_WIKI_IMPORT_ROWS=bind(p.kv,"rows"),
                 HERD_WIKI_IMPORT_STATE=bind(image.recurrent,"state"),
                 HERD_WIKI_IMPORT_TAIL=bind(image.raw_tail,"tail"))
        cli=[str(args.engine.resolve()),"--model",str(args.weights.resolve()),"--serve",
             "--batch","0","--no-draft","--lookup","0","--max-context","4096",
             "--prompt-batch","64","--kv","q8_0","--threads","4","--vram-reserve-mib","1536","--no-graphs"]
        req="WIKI_IMPORT_IMAGE "+",".join(map(str,tokens[:n]))+"\n"
        req+="GEN 24 temperature=0 top_k=1 "+",".join(map(str,tokens))+"\nQUIT\n"
        with (args.out/"fresh.out").open("x") as out,(args.out/"fresh.log").open("x") as err:
            subprocess.run(cli,input=req,text=True,stdout=out,stderr=err,env=env,check=True,timeout=240)
    stdout=(args.out/"fresh.out").read_text()
    if not any(row.startswith(f"WIKI_IMAGE_IMPORTED {n} ") for row in stdout.splitlines()):
        raise RuntimeError("no fresh native image import")
    result,=parse(stdout)
    result["text"]=load_tokenizer(args.tokenizer).decode(result["tokens"])
    result["correct"]=matches(result["text"],*fixture["want"])
    result["manifest"]=snapshot.model_image
    (args.out/"fresh.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
    if not result["correct"] or (result["reused"],result["read"])!=(n,len(tokens)-n):
        raise SystemExit(2)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("stage","restore"))
    for name in ("fixture","out","engine","weights","tokenizer"):
        cli.add_argument("--"+name,required=True,type=Path)
    args=cli.parse_args()
    args.out.mkdir(mode=0o700,parents=True,exist_ok=True)
    file=Store(args.out/"wiki.sqlite")
    depot=Images(args.out/"objects","synthetic")
    fixture=json.loads((args.fixture/"fixture.json").read_text())
    (stage if args.phase=="stage" else restore)(args,file,depot,fixture,engine_identity(args))
