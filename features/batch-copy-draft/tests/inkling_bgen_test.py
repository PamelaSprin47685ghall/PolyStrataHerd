"""Opt-in real Inkling 2 BGEN: compare per-slot tokens and prove accepted suffixes."""
import os
import queue
import re
import subprocess
import sys
import threading


def run(exe, model, selected):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HERD_", "STRATA_"))}
    env.update(HERD_MODULES=selected, HERD_BATCH_COPY_TRACE="1", STRATA_GPU_EXPERTS="1000")
    prompt = [371] + [149917, 157021, 161319, 220, 32329, 160581, 82, 150053, 149876, 161703, 153350, 13] * 8
    prompt += [149917, 157021, 161319, 220, 32329]
    ids = ",".join(map(str, prompt))
    p = subprocess.Popen([exe, "--model", model, "--serve", "--batch", "2", "--kv", "fp16",
                          "--max-context", "1024", "--window", "4", "--lookup", "3",
                          "--vram-reserve-mib", "768"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True, bufsize=1, env=env)
    lines, errors = queue.Queue(), []

    def stdout():
        for line in p.stdout:
            lines.put(line.strip())
        lines.put(None)

    def stderr():
        errors.extend(p.stderr)

    threading.Thread(target=stdout, daemon=True).start()
    threading.Thread(target=stderr, daemon=True).start()
    try:
        def next_line():
            line = lines.get(timeout=180)
            if line is None or line.startswith("ERR "):
                raise AssertionError((line, "".join(errors)))
            return line

        while not next_line().startswith("READY "):
            pass
        p.stdin.write(f"BCO 1 {ids}\nBGEN 0 32 temperature=0 {ids}\nBGEN 1 32 temperature=0 {ids}\n")
        p.stdin.flush()
        tokens, pending, done = {0: [], 1: []}, None, set()
        while len(done) < 2:
            parts = next_line().split()
            if parts[0] == "T":
                pending = int(parts[1])
            elif parts[0] == "BADM":
                assert pending is not None and parts[2] == "1", parts
                tokens[int(parts[1])].append(pending)
                pending = None
            elif parts[0] == "BT":
                tokens[int(parts[1])].append(int(parts[2]))
            elif parts[0] == "BDONE":
                slot = int(parts[1])
                assert int(parts[2]) == len(tokens[slot]) == 32 and parts[3] == "length", parts
                done.add(slot)
        return tokens, errors
    finally:
        p.terminate()
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


def main():
    model = os.environ.get("HERD_BATCH_COPY_INK_MODEL")
    if not model:
        print("set HERD_BATCH_COPY_INK_MODEL to the Inkling 2 Mini GGUF")
        return 77
    baseline, _ = run(sys.argv[1], model, "none")
    actual, trace = run(sys.argv[1], model, "batch-copy-draft")
    assert actual == baseline, (actual, baseline)
    assert any(re.search(r"active=2 .*offered=[1-9]\d* accepted=[1-9]", line) for line in trace), trace
    return 0


if __name__ == "__main__":
    sys.exit(main())
