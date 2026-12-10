"""One real equal-length Wiki edit: measure an unsafe hybrid against exact replay.

Runs a private diagnostic engine on synthetic facts. Neither experiment writes
any canonical Wiki file. A quality failure is a valid, recorded result; a
missing resume/read receipt or invalid exact control fails the experiment.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess

from serve.frontend import ChatTemplate
from serve.server import MockEngine, Service, load_tokenizer, openai_to_messages
from wiki_memory.loop import Call, append_turn, encode, execute, result_message, schemas

OLD = "cerulean-quartz-86"
OPTIONS = ("viridian-onyx-46", "emerald-topaz-46", "cerulean-onyx-46", "cerulean-quartz-46")
RETAINED = "ember-topaz-93"


def common(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


def render(svc, label):
    pages = {
        "Project Birch Lantern": "The access label for Birch Lantern is " + RETAINED + ".",
        "Project Marble Canary": "The access label for Marble Canary is " + label + ".",
        "Project Quartz Harbor": "The access label for Quartz Harbor is silver-river-70.",
    }
    messages = [{"role": "system", "content": (
        "Read the provided Wiki results as facts. Do not call tools. "
        "Answer with the exact two requested access labels and nothing else."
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
    args = parser.parse_args()
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    work = args.out.resolve()
    tok = load_tokenizer(args.tokenizer)
    svc = Service(MockEngine(tok, [""]), tok, ChatTemplate(args.tokenizer / "chat_template.jinja"))
    old, boundary = render(svc, OLD)
    for label in OPTIONS:
        new, n = render(svc, label)
        if len(new) == len(old) and n == boundary and new[boundary:] == old[boundary:]:
            break
    else:
        raise RuntimeError("no preregistered label produced equal layout")
    first = common(old, new) // 4 * 4
    last = (len(new) - common(old[::-1], new[::-1]) + 3) // 4 * 4
    assert 4 <= last-first <= 64 and 0 < first < last < boundary < len(new)
    (work / "fixture.json").write_text(json.dumps(dict(old=OLD, new=label, retained=RETAINED, first=first,
        last=last, boundary=boundary, original_tokens=old, edited_tokens=new), indent=2))
    env = dict(os.environ, HERD_MODULES="none", STRATA_GPU_EXPERTS=str(args.gpu_experts))
    cli = [str(args.engine.resolve()), "--model", str(args.weights.resolve()), "--serve",
           "--batch", "0", "--no-draft", "--lookup", "0", "--max-context", "4096",
           "--prompt-batch", "64", "--kv", "q8_0", "--threads", "4", "--vram-reserve-mib", "1536", "--no-graphs"]
    anchor, base, donor = (work / name for name in ("anchor.state", "old.state", "donor.rows"))
    interval = {"HERD_WIKI_PATCH_FIRST": str(first), "HERD_WIKI_PATCH_COUNT": str(last-first)}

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
        d = done[-1]
        return dict(reused=int(d[8]), read=int(d[14]), answer=tok.decode(ids))

    arm("seed", [gen(old[:first], True), f"SAVE {anchor}", gen(old[:boundary], True), f"SAVE {base}"])
    d = arm("donor", [f"RESTORE {anchor}", gen(new[:last], True)],
            interval | {"HERD_WIKI_CAPTURE_CHANGED_ROWS":str(donor)})
    stale = arm("stale", [f"RESTORE {base}", gen(old)])
    cold = arm("cold", [gen(new)])
    exact = arm("exact", [f"RESTORE {anchor}", gen(new)])
    approx = arm("graft", [f"RESTORE {base}", gen(new)], interval | {"HERD_WIKI_APPLY_CHANGED_ROWS":str(donor)})
    for got, expect in ((d,(first,last-first)), (cold,(0,len(new))),
                        (stale,(boundary,len(old)-boundary)),
                        (exact,(first,len(new)-first)), (approx,(boundary,len(new)-boundary))):
        assert (got["reused"],got["read"])==expect,(got,expect)

    def good(result):
        text = result["answer"]
        return label in text and RETAINED in text and OLD not in text

    controls_pass = (good(cold) and good(exact) and OLD in stale["answer"]
                     and RETAINED in stale["answer"] and label not in stale["answer"])
    result = dict(donor=d, stale=stale, cold=cold, exact=exact, graft=approx,
                  controls_pass=controls_pass, graft_quality_pass=controls_pass and good(approx),
                  computed_rows=dict(cold=cold["read"], exact=exact["read"], graft=d["read"]+approx["read"]))
    (work / "report.json").write_text(json.dumps(result, indent=2))
    if not controls_pass:
        raise RuntimeError("cold, exact, and stale controls did not discriminate this fixture")
    print("LIVE_WIKI_TRANSPLANT_MEASURED", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
