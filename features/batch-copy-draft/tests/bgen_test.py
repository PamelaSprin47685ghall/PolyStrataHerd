"""Opt-in BGEN integration with a real Sage-A1.5 checkpoint (no tokenizer required)."""

import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
from pathlib import Path


# The same chat template around four distinct repeated phrases. Distinct slots
# and output limits make a misplaced row or held token visible in the reply.
PREFIX = [248045, 846, 198, 37436, 279, 2614, 2943, 27130, 8240, 11, 18101,
          539, 12258, 11, 440, 874, 15673, 13, 5272, 411, 4581, 41019, 25, 198]
SUFFIX = [248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271]
PHRASES = [(1114, 5983, 6105, 6414, 2438), (6918, 13053, 20956, 9197, 8029),
           (4466, 5388, 14780, 11619, 7993), (21680, 28503, 36442, 69638, 22544)]
BUDGETS = [12, 15, 18, 21]


def run(exe, model, modules):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HERD_", "STRATA_"))}
    env.update(HERD_MODULES=modules, HERD_YARN_FACTOR="2", HERD_BATCH_COPY_TRACE="1",
               STRATA_GPU_EXPERTS=os.getenv("HERD_BATCH_COPY_SAGE_EXPERTS", "10240"))
    ids = [",".join(map(str, PREFIX + [first] + list((g, b, y, r) * (8 + bidx))[:-1] + SUFFIX))
           for bidx, (first, g, b, y, r) in enumerate(PHRASES)]
    admissions = [f"BCO {s} {ids[s]}" for s in range(1, len(ids))]
    admissions.extend(f"BGEN {s} {BUDGETS[s]} temperature=0 {prompt}" for s, prompt in enumerate(ids))
    with tempfile.TemporaryFile(mode="w+") as stderr, subprocess.Popen(
        [exe, "--model", model, "--serve", "--batch", str(len(ids)), "--max-context", os.getenv("HERD_BATCH_COPY_SAGE_CONTEXT", "524288"),
         "--kv", "q8_0", "--prompt-batch", "512", "--lookup", "3", "--vram-reserve-mib", "512"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr, text=True, env=env,
    ) as proc:
        lines = queue.Queue()

        def read_stdout():
            for line in proc.stdout:
                lines.put(line)
            lines.put(None)

        reader = threading.Thread(target=read_stdout)
        reader.start()
        replies, finished = {}, {}
        pending = None
        try:
            def next_line(timeout=30):
                line = lines.get(timeout=timeout)
                assert line is not None and not line.startswith("ERR "), line
                return line.split()

            while next_line(timeout=950)[0] != "READY":
                pass
            proc.stdin.write("\n".join(admissions) + "\n")
            proc.stdin.flush()
            while len(finished) < len(ids):
                fields = next_line()
                if fields[0] == "T":
                    assert pending is None
                    pending = int(fields[1])
                elif fields[0] == "BADM":
                    slot = int(fields[1])
                    assert fields[2] == "1" and pending is not None and slot not in replies, fields
                    replies[slot] = [pending]
                    pending = None
                elif fields[0] == "BT":
                    slot = int(fields[1])
                    assert slot not in finished, fields
                    replies[slot].append(int(fields[2]))
                elif fields[0] == "BDONE":
                    slot = int(fields[1])
                    assert slot not in finished and int(fields[2]) == len(replies[slot]), fields
                    assert fields[3] in ("stop", "length"), fields
                    if fields[3] == "length":
                        assert len(replies[slot]) == BUDGETS[slot], fields
                    finished[slot] = fields[3]
                else:
                    assert fields[0] in ("INFO", "RESUME", "PP", "DONE", "BCOK"), fields
            proc.stdin.write("QUIT\n")
            proc.stdin.close()
            assert proc.wait(timeout=180) == 0
        except BaseException:
            stderr.seek(0)
            print(stderr.read(), file=sys.stderr)
            raise
        finally:
            if proc.poll() is None:
                proc.kill()
            reader.join(timeout=5)
        stderr.seek(0)
        trace = re.findall(r"^\[herd-batch-copy\] active=(\d+) .* offered=(\d+) accepted=(\d+) .* slots=(\w+) offers=(\w+) keeps=(\w+)",
                           stderr.read(), re.MULTILINE)
    return (replies, finished), trace


def main():
    model = os.environ.get("HERD_BATCH_COPY_TEST_MODEL")
    if not model:
        print("set HERD_BATCH_COPY_TEST_MODEL to a Sage-A1.5 GGUF to run this GPU test")
        return 77
    assert Path(model).is_file(), model
    plain, no_trace = run(sys.argv[1], model, "yarn-rope")
    copy, trace = run(sys.argv[1], model, "yarn-rope,batch-copy-draft")
    assert plain == copy, (plain, copy)
    assert not no_trace
    assert any(int(active) == len(PHRASES) and int(offered) > 0 and int(accepted) > 0
               for active, offered, accepted, *_ in trace), trace
    hit = set()
    for _, _, _, slots, _, keeps in trace:
        active_slots = [i for i in range(len(PHRASES)) if int(slots, 16) & (1 << i)]
        hit.update(slot for j, slot in enumerate(active_slots) if (int(keeps, 16) >> (2 * j)) & 3)
    assert len(hit) >= 2, trace
    return 0


if __name__ == "__main__":
    sys.exit(main())
