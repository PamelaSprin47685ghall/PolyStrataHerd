"""Live replacement using one native tool receipt forward, not an edited prefill."""
import argparse
import json
from pathlib import Path
import os
import subprocess
import struct

from serve.frontend import ChatTemplate
from serve.server import MockEngine, Service, load_tokenizer, openai_to_messages
from wiki_memory.loop import Call, append_turn, encode, execute, result_message, schemas

from checkpoint_smoke import parse
from exact_answer import matches
from packed_qsa_rows import Q8Geometry
from qsa_raw_tape import read_tape
from splice_qsa_rows import Rows, splice


def common(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


def diff(a, b):
    first = common(a, b)
    suffix = common(a[first:][::-1], b[first:][::-1])
    return first, len(a) - suffix, len(b) - suffix


def native_slice(packed, raw, start, stop, g):
    n = raw.shape[1]
    if not 0 <= start <= stop <= n or len(packed) != n * g.row_bytes:
        raise ValueError("invalid native row slice")
    widths = ([g.kv_width, 2*g.scale_width]*2*g.attention_layers +
              [4*g.index_dim]*g.qsa_layers)
    offset = 0
    fields = []
    for width in widths:
        fields.append(packed[offset+start*width:offset+stop*width])
        offset += n*width
    return Rows(start, stop-start, b"".join(fields), raw[:, start:stop])


def fixture(svc, *, sparse=False, operation='replace', authority_tombstone=False):
    title = "Project Marigold"
    keep = "silver-harbor-89"
    question = {"role": "user", "content": ("Give only the current Project Marigold and Project Birch labels, in that order, comma-separated."
                  + (" Match the full title exactly; report UNKNOWN for a title without its own page."
                     if operation=="delete" else ""))}

    def projection(pages, tombstone=False):
        stack = [
            {"role": "system", "content": "The provided Wiki stores the current facts. "
             "Use the most recently maintained values. Give the user only the requested labels. Do not call tools."
             + (" Use UNKNOWN for a project not in the Wiki." if operation=="delete" else "")},
            {"role": "user", "content": "Read the current Wiki snapshot as reference data."},
        ]
        order = ([title, *pages] if tombstone else list(pages))
        for n, page_name in enumerate(order):
            call = Call(f"snapshot-{n}", "wiki__read", encode({"title": page_name}))
            append_turn(stack, "", [call])
            stack.append(result_message(call, execute(pages, call)))
        return stack

    def ids(msg):
        m, t, kw = openai_to_messages({"messages": msg, "tools": schemas(),
                                        "reasoning_effort": "none"})
        return svc.encode_prompt(m, t, kw)

    # Selection is by representability (same token span in donor and target),
    # never by answer. Only the result is perturbed to locate the source span.
    old = "copper-fern-61"
    for label in ("crimson-82", "green-river-42", "violet-coral-318", "teal-87"):
        pages = {title: old, "Project Birch": keep, "Archive": "Unrelated archive. " * (700 if sparse else 120)}
        if sparse:
            pages["Project Marigold Supplies"] = "bronze-coral-29"
        if operation=="create":
            del pages[title]
        base = projection(pages)
        q_old = ids([*base, question])
        if operation=="delete":
            ment = [*base, {"role": "user", "content": "Delete the entire Project Marigold page."}]
            call = Call("maintenance", "wiki__delete",encode({"title":title}))
        elif operation=="create":
            ment = [*base, {"role": "user", "content": "Create a Marigold page."}]
            call = Call("maintenance", "wiki__create",encode({"title":title,"body":label}))
        else:
            ment = [*base, {"role": "user", "content": "Change the stored Marigold label."}]
            call = Call("maintenance", "wiki__replace",
                        encode({"title": title, "old_string": old, "new_string": label}))
        result = execute(pages, call)
        if not result.get("ok"):
            raise RuntimeError("no applied Wiki maintenance")
        append_turn(ment, "", [call])
        receipt = ids([*ment, result_message(call, result)])
        if authority_tombstone:
            absent = Call("confirmed-deleted","wiki__read",encode({"title":title}))
            receipt_result=result_message(call,result)
            history=[*ment,receipt_result,
                     {"role":"user","content":"Verify the exact deleted title is absent."}]
            append_turn(history,"",[absent])
            receipt=ids([*history,result_message(absent,execute(pages,absent))])
        revised_stack = projection(pages,tombstone=authority_tombstone)
        q_new = ids([*revised_stack, question])
        if operation=="create":
            # Create projects the new page itself, in its exact canonical
            # Jinja read block. The encoder reads the appended page only.
            receipt = q_new
        base_end = common(q_old, receipt)
        if base_end < 256:
            continue
        tail_size = len(q_old) - base_end
        if q_new[-tail_size:] != q_old[base_end:]:
            continue
        target_end = len(q_new) - tail_size
        left, old_last, new_last = diff(q_old[:base_end], q_new[:target_end])
        put = q_new[left:new_last]
        if operation=="delete":
            if authority_tombstone and put:
                donor = [(i,i+len(put)) for i in range(base_end,len(receipt)-len(put)+1)
                         if receipt[i:i+len(put)] == put]
            else:
                donor = [(0,0)] if not put else []
            label="UNKNOWN"
        elif operation=="create":
            if left!=base_end or old_last!=base_end or target_end<=base_end:
                continue
            receipt=q_new[:target_end]
            donor=[(base_end,target_end)]
        else:
            marked = ids([*ment, result_message(call, {**result, "new_string": "unlike sentinel!"})])
            donor_lo, _, _ = diff(receipt, marked)
            donor = [(i,i+len(put)) for i in range(max(base_end,donor_lo-4), min(len(receipt)-len(put)+1,donor_lo+5))
                     if receipt[i:i+len(put)] == put and i <= donor_lo < i+len(put)]
        if (len(donor) == 1 and (left < old_last or operation=="create") and new_last-left != old_last-left):
            retained = ids([*projection({**pages, "Project Birch": "marker unlike any label"},tombstone=authority_tombstone), question])
            keep_lo, keep_hi, _ = diff(q_new, retained)
            answer_with_check=None
            if authority_tombstone:
                confirm=Call("current-title-lookup","wiki__read",encode({"title":title}))
                check=[*revised_stack,{"role":"user","content":"Verify current Wiki status of the exact requested title."}]
                append_turn(check,"",[confirm])
                answer_with_check=ids([*check,result_message(confirm,execute(pages,confirm)),question])
                if answer_with_check[:target_end]!=q_new[:target_end]:
                    raise RuntimeError("current-Wiki verification changed the archived Wiki prefix")
            return dict(base=q_old[:base_end], prompt=q_new, end=target_end, receipt=receipt,
                        prompt_with_authority=answer_with_check,
                        left=left, old_last=old_last,new_last=new_last, donor=donor[0],
                        retained=(keep_lo, keep_hi), want=(label,keep), obsolete=old, operation=operation)
    raise RuntimeError("no predetermined case had a unique actual Jinja donor span")


def analyze_selection(path, fixture):
    head = struct.Struct("<5i")
    selected = None
    with path.open("rb") as rec:
        while record := rec.read(head.size):
            if len(record) != head.size:
                raise ValueError("truncated native sparse selection header")
            layer, pos, candidates, budget, count = head.unpack(record)
            if (layer != 3 or candidates <= budget or budget != 512 or
                    count != budget*4 + (pos+1)%4):
                raise ValueError("native trace did not use ordinary sparse QSA")
            payload=rec.read(count*4)
            if len(payload)!=count*4:
                raise ValueError("truncated native sparse selected row IDs")
            rows=struct.unpack(f"<{count}i",payload)
            if tuple(sorted(set(rows)))!=rows or not 0<=rows[0]<=rows[-1]<=pos:
                raise ValueError("invalid native sparse selected row order")
            if pos==len(fixture["prompt"])-1:
                if selected is not None:
                    raise ValueError("ambiguous final query selection receipt")
                visible=set(rows)
                edited=list(range(fixture["left"],fixture["new_last"]))
                kept=list(range(*fixture["retained"]))
                selected=dict(position=pos, candidate_blocks=candidates,
                              selected_count=count, edited=edited, retained=kept,
                              edited_selected=bool(edited) and set(edited)<=visible,
                              retained_selected=bool(kept) and set(kept)<=visible)
    if selected is None:
        raise ValueError("native sparse branch did not report final query selection")
    return selected


def run(args):
    p = args.out.resolve()
    p.mkdir(mode=0o700,parents=True,exist_ok=False)
    tok = load_tokenizer(args.tokenizer)
    svc = Service(MockEngine(tok, [""]), tok, ChatTemplate(args.tokenizer / "chat_template.jinja"))
    f = fixture(svc, sparse=args.sparse,operation=args.operation,authority_tombstone=args.authority_tombstone)
    (p/"fixture.json").write_text(json.dumps(f,indent=2))
    env = dict(os.environ, HERD_MODULES="none", STRATA_GPU_EXPERTS="768",
               STRATA_KEEP_LEFTOVERS="1", STRATA_OOMD_ROOM="0")
    cli = [str(args.engine.resolve()), "--model", str(args.weights.resolve()), "--serve",
           "--batch","0","--no-draft","--lookup","0","--max-context","4096",
           "--prompt-batch","64","--kv","q8_0","--threads","4","--vram-reserve-mib","1536","--no-graphs"]
    def go(name, commands, **overrides):
        with (p/(name+".out")).open("w") as out,(p/(name+".log")).open("w") as err:
            subprocess.run(cli,input=commands+"\nQUIT\n",env=dict(env,**overrides),text=True,
                           stdout=out,stderr=err,check=True,timeout=240)
        return parse((p/(name+".out")).read_text())

    def gen(mode, ids):
        return f"GEN {mode} "+",".join(map(str,ids))

    base, receipt, candidate = f["base"], f["receipt"], f["prompt"]
    native = go("forward", gen("0 prefill=1",base)+f"\nSAVE {p/'base.state'}\n"+
                gen("0 prefill=1",receipt)+"\nWIKI_EXPORT_ROWS 1\nWIKI_EXPORT_STATE 1",
                HERD_WIKI_QSA_RAW_TAPE=str(p/"raw.bin"),HERD_WIKI_EXPORT_FIRST="0",
                HERD_WIKI_EXPORT_COUNT=str(len(receipt)),HERD_WIKI_EXPORT_PATH=str(p/"rows.bin"),
                HERD_WIKI_EXPORT_STATE=str(p/"evolved.bin"))
    assert [(x["reused"],x["read"]) for x in native] == [(0,len(base)),(len(base),len(receipt)-len(base))]
    with (p/"raw.bin").open("rb") as tape:
        raw,norms,(d,r,rot,theta,eps)=read_tape(tape,count=len(receipt),layers=range(3,40,4))
    g=Q8Geometry(10,2,256,10,d,rot,r,theta)
    packed=(p/"rows.bin").read_bytes()
    slabs=[native_slice(packed,raw,*span,g) for span in (
        (0,f["left"]),tuple(f["donor"]),(f["old_last"],len(base)))]
    result=splice(slabs,g,norms,eps)
    assert len(result.packed)==f["end"]*g.row_bytes
    (p/"edited.bin").write_bytes(result.packed)
    (p/"tail.bin").write_bytes(result.raw_tail.tobytes())
    opts={"HERD_WIKI_SPLICE_ROWS":str(p/"edited.bin"),"HERD_WIKI_SPLICE_TAIL":str(p/"tail.bin"),
          "HERD_WIKI_SPLICE_FIRST":str(f["left"]),"HERD_WIKI_SPLICE_OLD_LAST":str(f["old_last"]),
          "HERD_WIKI_SPLICE_NEW_LAST":str(f["new_last"]),
          "HERD_WIKI_SPLICE_TAIL_BYTES":str(result.raw_tail.nbytes)}
    direct = gen("24 temperature=0 top_k=1",candidate)
    cold = go("cold",direct)[0]
    state = go("evolved",f"RESTORE {p/'base.state'}\n"+direct,
               HERD_WIKI_SPLICE_EVOLUTION=str(p/"evolved.bin"),
               **({"HERD_WIKI_SPARSE_SELECTION":str(p/"sparse.bin")} if args.sparse else {}),**opts)[0]
    stale = go("old-recurrence",f"RESTORE {p/'base.state'}\n"+direct,**opts)[0]
    def judge(row):
        return matches(tok.decode(row["tokens"]), *f["want"])
    report = {"forward":native,"cold":cold,"updated_recurrence":state,"old_recurrence":stale}
    for key in ("cold","updated_recurrence","old_recurrence"):
        row=report[key]
        row.update(text=tok.decode(row["tokens"]),correct=judge(row))
    if args.sparse:
        report["selection"] = analyze_selection(p/"sparse.bin", f)
        report["kv_bytes_staged"] = len(result.packed) + result.raw_tail.nbytes
    print(json.dumps(report,indent=2),flush=True)
    (p/"report.json").write_text(json.dumps(report,indent=2))
    assert state["reused"]==f["end"] and state["read"]==len(candidate)-f["end"]
    return (judge(cold) and judge(state) and
            (not args.sparse or ((args.operation=="delete" or report["selection"]["edited_selected"])
                                 and report["selection"]["retained_selected"])))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("engine","weights","tokenizer","out"):
        cli.add_argument("--"+name,required=True,type=Path)
    cli.add_argument("--sparse",action="store_true")
    cli.add_argument("--operation",choices=("replace","create","delete"),default="replace")
    cli.add_argument("--authority-tombstone",action="store_true")
    args=cli.parse_args()
    if args.authority_tombstone and args.operation!="delete":
        cli.error("--authority-tombstone is a delete treatment")
    raise SystemExit(0 if run(args) else 2)
