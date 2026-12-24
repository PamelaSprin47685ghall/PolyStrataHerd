"""Diagnose/repair native deletion by refreshing only the changed seam."""
import argparse
import json
from pathlib import Path
import os
import subprocess

from checkpoint_smoke import parse
from exact_answer import matches
from live_maintenance_evolution import native_slice
from packed_qsa_rows import Q8Geometry
from qsa_raw_tape import read_tape
from serve.server import load_tokenizer
from splice_qsa_rows import splice


def run(args):
    p=args.out.resolve()
    p.mkdir(mode=0o700,parents=True,exist_ok=False)
    old=args.fixture
    fixture=json.loads((old/"fixture.json").read_text())
    baseline=json.loads((old/"report.json").read_text())
    if not baseline["cold"]["correct"] or fixture["operation"]!="delete":
        raise ValueError("the seam experiment requires a passing delete cold comparator")
    suffix_begin=fixture["new_last"]
    cutoff=suffix_begin+args.repair_rows
    left=fixture["left"]
    if not 0<args.repair_rows<=256 or not left<cutoff<fixture["end"]:
        raise ValueError("bounded repair did not cross the edited seam")
    cli=[str(args.engine.resolve()),"--model",str(args.weights.resolve()),"--serve",
         "--batch","0","--no-draft","--lookup","0","--max-context","4096",
         "--prompt-batch","64","--kv","q8_0","--threads","4","--vram-reserve-mib","1536","--no-graphs"]
    env=dict(os.environ,HERD_MODULES="none",STRATA_GPU_EXPERTS="768",
             STRATA_KEEP_LEFTOVERS="1",STRATA_OOMD_ROOM="0")
    def go(name,cmd,**override):
        with (p/(name+".out")).open("w") as out,(p/(name+".log")).open("w") as err:
            subprocess.run(cli,input=cmd+"\nQUIT\n",env=dict(env,**override),text=True,
                           stdout=out,stderr=err,check=True,timeout=240)
        return parse((p/(name+".out")).read_text())

    comma=lambda ids:",".join(map(str,ids))
    base, revised=fixture["base"],fixture["prompt"]
    if base[:left]!=revised[:left]:
        raise ValueError("not a common checkpoint")
    checkpoint=p/"before-deleted-page.state"
    go("initial-provisioning","GEN 0 prefill=1 "+comma(base[:left])+f"\nSAVE {checkpoint}")
    refreshed,=go("seam",f"RESTORE {checkpoint}\nGEN 0 prefill=1 "+comma(revised[:cutoff])+
                   "\nWIKI_EXPORT_ROWS 1",
                   HERD_WIKI_QSA_RAW_TAPE=str(p/"seam.raw"),
                   HERD_WIKI_EXPORT_FIRST=str(left),HERD_WIKI_EXPORT_COUNT=str(cutoff-left),
                   HERD_WIKI_EXPORT_PATH=str(p/"seam.rows"))
    if (refreshed["reused"],refreshed["read"])!=(left,cutoff-left):
        raise ValueError("native seam repair unexpectedly reread the Wiki prefix")
    with (p/"seam.raw").open("rb") as f:
        repaired,norm,(d,r,rot,theta,eps)=read_tape(f,count=cutoff,start=left,layers=range(3,40,4))
    with (old/"raw.bin").open("rb") as f:
        raw,_,_=read_tape(f,count=len(fixture["receipt"]),layers=range(3,40,4))
    g=Q8Geometry(10,2,256,10,d,rot,r,theta)
    packed=(old/"rows.bin").read_bytes()
    from splice_qsa_rows import Rows
    donor=Rows(left,cutoff-left,(p/"seam.rows").read_bytes(),repaired)
    keep_from=fixture["old_last"]+args.repair_rows
    slabs=[native_slice(packed,raw,0,left,g),donor,
           native_slice(packed,raw,keep_from,len(base),g)]
    result=splice(slabs,g,norm,eps)
    (p/"verified.rows").write_bytes(result.packed)
    (p/"verified.tail").write_bytes(result.raw_tail.tobytes())
    answer,=go("query","WIKI_IMPORT_IMAGE "+comma(revised[:fixture["end"]])+
              "\nGEN 24 temperature=0 top_k=1 "+comma(revised),
              HERD_WIKI_IMPORT_ROWS=str(p/"verified.rows"),HERD_WIKI_IMPORT_STATE=str(old/"evolved.bin"),
              HERD_WIKI_IMPORT_TAIL=str(p/"verified.tail"))
    if (answer["reused"],answer["read"])!=(fixture["end"],len(revised)-fixture["end"]):
        raise RuntimeError("native edited query unexpectedly replayed the Wiki")
    tok=load_tokenizer(args.tokenizer)
    answer["text"]=tok.decode(answer["tokens"])
    answer["correct"]=matches(answer["text"],*fixture["want"])
    out={"seam_fresh_tokens":refreshed["read"],"query":answer,
         "mark_precomputed_while_provisioning":left,"repair_rows":args.repair_rows}
    (p/"report.json").write_text(json.dumps(out,indent=2))
    print(json.dumps(out,indent=2),flush=True)
    return answer["correct"]


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("fixture","out","engine","weights","tokenizer"):
        cli.add_argument("--"+name,required=True,type=Path)
    cli.add_argument("--repair-rows",type=int,required=True)
    raise SystemExit(0 if run(cli.parse_args()) else 2)
