"""Experimental aligned insertion/deletion of a native-rendered synthetic Wiki page."""
import argparse
import json
import os
from pathlib import Path
import subprocess

from packed_qsa_rows import Q8Geometry, relocate

from exact_answer import matches
from serve.frontend import ChatTemplate
from serve.server import MockEngine, Service, load_tokenizer, openai_to_messages
from wiki_memory.loop import Call, append_turn, encode, execute, result_message, schemas

OLD = "cerulean-quartz-86"
# First short structural match is chosen, before any model result is observed.
PADDING = ("", " Archive.", " Durable reference.", " Primary reference only.",
           " Source: reference inventory.", " Source: retained project index.",
           " Source: synthetic benchmark inventory.", " Source: private synthetic project index.")
GEOMETRY = Q8Geometry(10, 2, 256, 10, 128, 64, 4, .6042963862419128)
RETAINED = "ember-topaz-93"


def common(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


def render(svc, label, padding=""):
    pages = {
        "Project Birch Lantern": "The access label for Birch Lantern is " + RETAINED + ".",
        "Project Quartz Harbor": "The access label for Quartz Harbor is silver-river-70. " +
            "This unrelated project page contains inventory of empty blue boxes, nothing about other projects. " * 7,
    }
    if label is not None:
        pages["Project Marble Canary"] = f"The access label for Marble Canary is {label}." + padding
    messages = [{"role": "system", "content": (
        "Read the provided Wiki results as facts. Do not call tools. "
        "Answer with only the two requested access labels. Use UNKNOWN for a project not in the Wiki."
    )}, {"role": "user", "content": "Read the current Wiki snapshot as reference data."}]
    for i, title in enumerate(sorted(pages)):
        call = Call(f"wiki-snapshot-{i}", "wiki__read", encode({"title": title}))
        append_turn(messages, "", [call])
        messages.append(result_message(call, execute(pages, call)))
    messages.append({"role": "user", "content": "Give the exact access labels for Marble Canary "
                     "and Birch Lantern, in that order. Separate them with a comma."})
    m, tools, kwargs = openai_to_messages({"messages": messages, "tools": schemas(),
                                          "reasoning_effort": "none"})
    ids = svc.encode_prompt(m, tools, kwargs)
    boundary = svc.resolve_prefix({"messages": len(m)-1}, m, tools, kwargs, ids)["tokens"]
    return ids, boundary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("engine", "weights", "tokenizer", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--gpu-experts", type=int, default=768)
    parser.add_argument("--state-ablation", action="store_true",
                        help="rerun with separately full-prefilled exact recurrence or exact suffix K/V")
    parser.add_argument("--operation", choices=("create", "delete"), required=True)
    args = parser.parse_args()
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    work = args.out.resolve()
    tok = load_tokenizer(args.tokenizer)
    svc = Service(MockEngine(tok, [""]), tok, ChatTemplate(args.tokenizer / "chat_template.jinja"))
    for padding in PADDING:
        present, p_end = render(svc, OLD, padding)
        absent, a_end = render(svc, None)
        p_bound, a_bound = p_end//4*4, a_end//4*4
        if args.operation == "create":
            old, new, old_bound, new_bound = absent, present, a_bound, p_bound
            stale_want, label, forbidden = "UNKNOWN", OLD, "UNKNOWN"
        else:
            old, new, old_bound, new_bound = present, absent, p_bound, a_bound
            stale_want, label, forbidden = OLD, "UNKNOWN", OLD
        delta = len(new) - len(old)
        if not delta or delta % 4 or old_bound + delta != new_bound or old[old_bound:] != new[new_bound:]:
            continue
        first = common(old, new)//4*4
        # Pure insertions/deletions can have overlapping equal prefix
        # and suffix (shared tags are not unique). Do not assign any of
        # that overlap to a negative-sized donor interval.
        old_last = max(first, first-delta, (len(old)-common(old[::-1], new[::-1])+3)//4*4)
        new_last = old_last + delta
        if (0 < first <= min(old_last, new_last) and 0 <= old_last-first <= 128
                and 0 <= new_last-first <= 128 and old_bound-old_last >= 64):
            break
    else:
        raise RuntimeError("no preregistered shape passed the aligned candidate gates")
    boundary = new_bound
    suffix = old_bound - old_last
    (work / "fixture.json").write_text(json.dumps(dict(old=stale_want, new=label, retained=RETAINED,
        first=first, old_last=old_last, new_last=new_last, old_bound=old_bound, new_bound=new_bound,
        original_tokens=old, edited_tokens=new, padding=padding), indent=2))
    env = dict(os.environ, HERD_MODULES="none", STRATA_GPU_EXPERTS=str(args.gpu_experts))
    cli = [str(args.engine.resolve()), "--model", str(args.weights.resolve()), "--serve",
           "--batch", "0", "--no-draft", "--lookup", "0", "--max-context", "4096",
           "--prompt-batch", "64", "--kv", "q8_0", "--threads", "4", "--vram-reserve-mib", "1536", "--no-graphs"]
    anchor, base, donor = (work / name for name in ("anchor.state", "old.state", "donor.rows"))
    slab = work / "old-suffix.rows"
    shifted = work / "new-suffix.rows"
    interval = {"HERD_WIKI_PATCH_FIRST": str(first), "HERD_WIKI_PATCH_COUNT": str(new_last-first),
                "HERD_WIKI_PATCH_OLD_COUNT": str(old_last-first), "HERD_WIKI_SHIFTED_SUFFIX": str(shifted)}

    def gen(ids, prefill=False):
        return ("GEN 0 prefill=1 " if prefill else "GEN 48 temperature=0 top_k=1 ") + ",".join(map(str, ids))

    def arm(name, lines, opts=None):
        with (work / f"{name}.log").open("w") as err, (work / f"{name}.out").open("w") as out:
            subprocess.run(cli, input="\n".join([*lines,"QUIT",""]), text=True, env=env | (opts or {}),
                           timeout=240, stdout=out, stderr=err, check=True)
        text = (work / f"{name}.out").read_text()
        if any(line.startswith("ERR ") for line in text.splitlines()):
            raise RuntimeError(f"{name}: native protocol error")
        done = [line.split() for line in text.splitlines() if line.startswith("DONE ")]
        ids = [int(line.split()[1]) for line in text.splitlines() if line.startswith("T ")]
        if not done:
            if lines[-1] != "WIKI_EXPORT_ROWS 1" or not any(line.startswith(f"WIKI_EXPORTED {suffix} ")
                                                           for line in text.splitlines()):
                raise RuntimeError(f"{name}: no native row export receipt")
            return dict(reused=0, read=0, answer="")
        d = done[-1]
        return dict(reused=int(d[8]), read=int(d[14]), answer=tok.decode(ids))

    arm("seed", [gen(old[:first], True), f"SAVE {anchor}", gen(old[:old_bound], True), f"SAVE {base}"])
    arm("export", [f"RESTORE {base}", "WIKI_EXPORT_ROWS 1"],
        {"HERD_WIKI_EXPORT_FIRST":str(old_last), "HERD_WIKI_EXPORT_COUNT":str(suffix),
         "HERD_WIKI_EXPORT_PATH":str(slab)})
    shifted.write_bytes(relocate(slab.read_bytes(), start=old_last, count=suffix,
                                 new_start=new_last, geometry=GEOMETRY))
    if new_last > first:
        d = arm("donor", [f"RESTORE {anchor}", gen(new[:new_last], True)],
                interval | {"HERD_WIKI_CAPTURE_CHANGED_ROWS":str(donor)})
        assert (d["reused"], d["read"]) == (first, new_last-first)
    else:
        d = dict(reused=0, read=0, answer="")
    stale = arm("stale", [f"RESTORE {base}", gen(old)])
    cold = arm("cold", [gen(new)])
    exact = arm("exact", [f"RESTORE {anchor}", gen(new)])
    approx = arm("graft", [f"RESTORE {base}", gen(new)], interval | {"HERD_WIKI_APPLY_CHANGED_ROWS":str(donor)})
    for got, expect in ((cold,(0,len(new))),
                        (stale,(old_bound,len(old)-old_bound)),
                        (exact,(first,len(new)-first)), (approx,(boundary,len(new)-boundary))):
        assert (got["reused"],got["read"])==expect,(got,expect)

    controls_pass = (matches(cold["answer"], label, RETAINED)
                     and matches(exact["answer"], label, RETAINED)
                     and matches(stale["answer"], stale_want, RETAINED))

    result = dict(operation=args.operation, shifted_rows=suffix, donor=d, stale=stale, cold=cold, exact=exact, graft=approx,
                  controls_pass=controls_pass, graft_quality_pass=controls_pass and matches(approx["answer"], label, RETAINED),
                  computed_rows=dict(cold=cold["read"], exact=exact["read"], graft=d["read"]+approx["read"]))
    if args.state_ablation:
        fresh_state, fresh_suffix = work / "fresh.state", work / "fresh.rows"
        receipt = arm("ablate-oracle", [gen(new[:boundary], True), "WIKI_EXPORT_STATE 1", "WIKI_EXPORT_ROWS 1"],
            {"HERD_WIKI_EXPORT_STATE": str(fresh_state), "HERD_WIKI_EXPORT_FIRST": str(new_last),
             "HERD_WIKI_EXPORT_COUNT": str(suffix), "HERD_WIKI_EXPORT_PATH": str(fresh_suffix)})
        assert receipt["reused"] == 0 and receipt["read"] == boundary
        assert fresh_state.stat().st_size and fresh_suffix.stat().st_size == shifted.stat().st_size
        def compare_ablation(name, opts):
            actual = arm(name, [f"RESTORE {base}", gen(new)],
                         interval | {"HERD_WIKI_APPLY_CHANGED_ROWS":str(donor)} | opts)
            assert (actual["reused"],actual["read"]) == (boundary,len(new)-boundary)
            return dict(**actual, quality_pass=matches(actual["answer"], label, RETAINED))
        result["ablation"] = {
            "oracle_rows_not_a_local_optimization":receipt["read"],
            "exact_serialized_state":compare_ablation("ablate-recurrent", {"HERD_WIKI_ORACLE_STATE":str(fresh_state)}),
            "exact_suffix_kv":compare_ablation("ablate-suffix-kv", {"HERD_WIKI_SHIFTED_SUFFIX":str(fresh_suffix)}),
        }
    (work / "report.json").write_text(json.dumps(result, indent=2))
    if not controls_pass:
        raise RuntimeError("cold, exact, and stale controls did not discriminate this fixture")
    print("LIVE_WIKI_SHIFT_MEASURED", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
