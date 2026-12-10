"""Native sequential delete+create: old semantics must not win over the new fact."""
import argparse
import json
import os
from pathlib import Path
import subprocess

from serve.frontend import ChatTemplate
from serve.server import MockEngine, Service, load_tokenizer, openai_to_messages
from wiki_memory.loop import Call, append_turn, encode, execute, result_message, schemas

from checkpoint_smoke import parse
from exact_answer import matches
from live_maintenance_evolution import common,diff,native_slice
from packed_qsa_rows import Q8Geometry
from qsa_raw_tape import read_tape
from splice_qsa_rows import splice


def construct(svc):
    title="Project Marigold"
    old,new,keep="copper-fern-61","crimson-82","silver-harbor-89"
    question={"role":"user","content":"Give only the current Project Marigold and Project Birch labels, in that order, comma-separated."}
    instruction={"role":"system","content":"The provided Wiki stores the current facts. "
                 "Use recently written values rather than superseded facts. Give only the requested labels. Do not call tools."}

    def projection(pages):
        stack=[instruction,{"role":"user","content":"Read the current Wiki snapshot as reference data."}]
        for i,k in enumerate(pages):
            c=Call(f"snapshot-{i}","wiki__read",encode({"title":k}))
            append_turn(stack,"",[c])
            stack.append(result_message(c,execute(pages,c)))
        return stack

    def ids(messages):
        m,t,kw=openai_to_messages({"messages":messages,"tools":schemas(),"reasoning_effort":"none"})
        return svc.encode_prompt(m,t,kw)

    pages={title:old,"Project Birch":keep,"Archive":"Unrelated archive. "*700,
           "Project Marigold Supplies":"bronze-coral-29"}
    context=projection(pages)
    old_query=ids([*context,question])
    before=[*context,{"role":"user","content":"Delete the Marigold page and write a new fact for that exact same title."}]
    delete=Call("delete-old","wiki__delete",encode({"title":title}))
    created=Call("create-new","wiki__create",encode({"title":title,"body":new}))
    append_turn(before,"",[delete])
    receipt=execute(pages,delete)
    if not receipt["ok"] or title in pages:
        raise ValueError("the real delete executor did not remove the old fact")
    before.append(result_message(delete,receipt))
    mid_query=ids([*projection(pages),question])
    append_turn(before,"",[created])
    receipt=execute(pages,created)
    if not receipt["ok"] or pages[title]!=new:
        raise ValueError("the real create executor did not write the new fact")
    before.append(result_message(created,receipt))
    read=Call("project-donor","wiki__read",encode({"title":title}))
    append_turn(before,"",[read])
    before.append(result_message(read,execute(pages,read)))
    maintenance=ids(before)
    final=ids([*projection(pages),question])
    old_end=common(old_query,maintenance)
    tail=old_query[old_end:]
    if old_end<=2052 or not tail or list(mid_query[-len(tail):])!=tail or list(final[-len(tail):])!=tail:
        raise ValueError("unaligned native render question tail")
    mid_end=len(mid_query)-len(tail)
    final_end=len(final)-len(tail)
    a,last_old,last_mid=diff(old_query[:old_end],mid_query[:mid_end])
    b,last_mid_create,last_new=diff(mid_query[:mid_end],final[:final_end])
    # The donor inserts before the final two identical Jinja control IDs,
    # not necessarily at the last native prefix row.
    if a!=last_mid or b!=last_mid_create or b<a or final_end-last_new!=mid_end-b:
        raise ValueError("the true native delete/recreate did not produce pure removal and insertion")
    old_insert=b+(last_old-a)
    added=final[b:last_new]
    positions=[i for i in range(old_end,len(maintenance)-len(added)+1)
               if maintenance[i:i+len(added)]==added]
    if len(positions)!=1:
        raise ValueError("could not uniquely identify the new native Wiki page in real tool results")
    donor=positions[0]
    return dict(base=old_query[:old_end],prompt=final,old_prompt=old_query,receipt=maintenance,
                logical_end=final_end,removed=(a,last_old),insert_before=old_insert,donor=(donor,donor+len(added)),
                old=old,want=(new,keep))


def run(args):
    p=args.out.resolve()
    p.mkdir(mode=0o700,parents=True,exist_ok=False)
    tok=load_tokenizer(args.tokenizer)
    svc=Service(MockEngine(tok,[""]),tok,ChatTemplate(args.tokenizer/"chat_template.jinja"))
    f=construct(svc)
    (p/"fixture.json").write_text(json.dumps(f,indent=2))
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
    base,receipt=f["base"],f["receipt"]
    initial,forward=go("native-receipts","GEN 0 prefill=1 "+comma(base)+
                       "\nGEN 0 prefill=1 "+comma(receipt)+"\nWIKI_EXPORT_ROWS 1\nWIKI_EXPORT_STATE 1",
                       HERD_WIKI_QSA_RAW_TAPE=str(p/"raw.bin"),HERD_WIKI_EXPORT_FIRST="0",
                       HERD_WIKI_EXPORT_COUNT=str(len(receipt)),HERD_WIKI_EXPORT_PATH=str(p/"raw.rows"),
                       HERD_WIKI_EXPORT_STATE=str(p/"evolved.state"))
    assert forward["reused"]==len(base) and forward["read"]==len(receipt)-len(base)
    with (p/"raw.bin").open("rb") as tape:
        raw,norm,(d,r,rot,theta,eps)=read_tape(tape,count=len(receipt),layers=range(3,40,4))
    g=Q8Geometry(10,2,256,10,d,rot,r,theta)
    packed=(p/"raw.rows").read_bytes()
    a,last=f["removed"]
    old_insert=f["insert_before"]
    spans=[native_slice(packed,raw,*span,g) for span in
           ((0,a),(last,old_insert),f["donor"],(old_insert,len(base))) if span[0]<span[1]]
    donor_len=f["donor"][1]-f["donor"][0]
    image=splice(spans,g,norm,eps)
    n=f["logical_end"]
    assert len(image.packed)==n*g.row_bytes
    (p/"edited.rows").write_bytes(image.packed)
    (p/"edited.tail").write_bytes(image.raw_tail.tobytes())
    query="GEN 24 temperature=0 top_k=1 "+comma(f["prompt"])
    old_answer,=go("old-positive","GEN 24 temperature=0 top_k=1 "+comma(f["old_prompt"]))
    cold,=go("new-cold",query)
    local,=go("new-local","WIKI_IMPORT_IMAGE "+comma(f["prompt"][:n])+"\n"+query,
              HERD_WIKI_IMPORT_ROWS=str(p/"edited.rows"),HERD_WIKI_IMPORT_TAIL=str(p/"edited.tail"),
              HERD_WIKI_IMPORT_STATE=str(p/"evolved.state"))
    checks={"old_positive":old_answer,"new_cold":cold,"new_local":local}
    for arm,m in checks.items():
        m["text"]=tok.decode(m["tokens"])
        want=(f["old"],f["want"][1]) if arm=="old_positive" else f["want"]
        m["correct"]=matches(m["text"],*want)
    report={"answers":checks,"forward":forward,"removed_rows":last-a,"created_rows":donor_len}
    (p/"report.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)
    return (all(x["correct"] for x in checks.values()) and
            (local["reused"],local["read"])==(n,len(f["prompt"])-n))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("fixture","out","engine","weights","tokenizer"):
        cli.add_argument("--"+name,required=name!="fixture",type=Path)
    raise SystemExit(0 if run(cli.parse_args()) else 2)
