"""Measure single-slot native checkpoint restore against live and cold replay."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def parse(stdout):
    turns = []
    tokens = []
    for line in stdout.splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == "ERR":
            raise RuntimeError(line)
        if p[0] == "T":
            tokens.append(int(p[1]))
        if p[0] == "DONE":
            row = dict(generated=int(p[1]), prompt=int(p[2]), prompt_ms=float(p[3]),
                       reused=int(p[8]), read=int(p[14]), tokens=tokens)
            if row["generated"] != len(tokens) or row["prompt"] != row["reused"] + row["read"]:
                raise RuntimeError(f"inconsistent native counters: {row}")
            turns.append(row)
            tokens = []
    if tokens:
        raise RuntimeError("unterminated generation")
    return turns


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prefix", type=int, default=2051)
    parser.add_argument("--tokens", type=Path, required=True, help="JSON array with prefix + 1 native IDs")
    parser.add_argument("--edit-controls", action="store_true",
                        help="also restore and cold-replay changes on both sides of the anchor")
    parser.add_argument("--timeout", type=int, default=1200)
    parser.add_argument("engine", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("flags", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    ids = json.loads(args.tokens.read_text())
    if not isinstance(ids, list) or len(ids) != args.prefix + 1 or any(type(t) is not int or t < 0 for t in ids):
        parser.error("expected a JSON array of prefix + 1 nonnegative token IDs")
    if args.edit_controls and args.prefix < 2:
        parser.error("--edit-controls requires --prefix >= 2")
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    snap = args.out.resolve() / "native.state"
    if any(c.isspace() for c in str(snap)):
        parser.error("native protocol requires a whitespace-free snapshot path")
    base = [str(args.engine.resolve()), "--model", str(args.weights.resolve()), "--serve",
            "--batch", "0", "--no-draft", "--lookup", "0", *args.flags]
    env = dict(os.environ, HERD_MODULES="none", HERD_SEAM_TRACE="1")
    identity = dict(argv=base, binary_sha256=digest(args.engine), model_sha256=digest(args.weights),
                    tokens_sha256=digest(args.tokens))
    (args.out / "identity.json").write_text(json.dumps(identity, indent=2) + "\n")

    def run(name, commands, marker, count):
        start = time.monotonic()
        with (args.out / f"{name}.stderr").open("w") as err, (args.out / f"{name}.stdout").open("w") as out:
            subprocess.run(base, input=commands + "\nQUIT\n", text=True, stdout=out, stderr=err,
                           env=env, timeout=args.timeout, check=True)
        raw = (args.out / f"{name}.stdout").read_text()
        turns = parse(raw)
        if len(turns) != count or (marker and not any(l.startswith(marker) for l in raw.splitlines())):
            raise RuntimeError(f"{name}: missing native receipt; inspect {args.out}")
        return dict(wall_s=round(time.monotonic() - start, 3), turns=turns)

    prefix = ",".join(map(str, ids[:-1]))
    full = ",".join(map(str, ids))
    gen = f"GEN 8 temperature=0 top_k=1 {full}"
    live = run("live", f"GEN 0 prefill=1 {prefix}\nSAVE {snap}\n{gen}", "SAVED ", 2)
    if not snap.is_file() or not snap.stat().st_size:
        raise RuntimeError("missing native archive")
    restored = run("restored", f"RESTORE {snap}\n{gen}", "RESTORED ", 1)
    cold = run("cold", gen, None, 1)
    report = dict(archive_bytes=snap.stat().st_size, live=live, restored=restored, cold=cold)
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    a, b, c = (run["turns"][-1] for run in (live, restored, cold))
    if (a["reused"], a["read"], b["reused"], b["read"], c["reused"], c["read"]) != (
            args.prefix, 1, args.prefix, 1, 0, args.prefix + 1):
        raise RuntimeError("reuse/read counters do not match test gates")
    if len(c["tokens"]) != 8 or not a["tokens"] == b["tokens"] == c["tokens"]:
        raise RuntimeError("greedy continuation mismatch")
    if args.edit_controls:
        for name, offset in (("after_anchor", args.prefix), ("before_anchor", args.prefix - 2)):
            edited = ids.copy()
            edited[offset] = 42 if edited[offset] != 42 else 43
            edit_gen = "GEN 8 temperature=0 top_k=1 " + ",".join(map(str, edited))
            restore_edit = run(name + "-restored", f"RESTORE {snap}\n{edit_gen}", "RESTORED ", 1)
            cold_edit = run(name + "-cold", edit_gen, None, 1)
            x, y = restore_edit["turns"][0], cold_edit["turns"][0]
            report[name] = dict(offset=offset, restored=restore_edit, cold=cold_edit)
            (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
            valid_anchor = x["reused"] == offset if name == "after_anchor" else x["reused"] <= offset
            if (not valid_anchor or y["reused"] != 0 or y["read"] != len(ids)
                    or x["prompt"] != len(ids) or len(y["tokens"]) != 8 or x["tokens"] != y["tokens"]):
                raise RuntimeError(f"{name}: edit replay differed from exact cold control")
    print("NATIVE_CHECKPOINT_SMOKE_PASS", args.out / "report.json", flush=True)


if __name__ == "__main__":
    main()
