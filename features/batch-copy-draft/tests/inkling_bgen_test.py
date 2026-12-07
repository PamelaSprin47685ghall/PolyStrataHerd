"""Opt-in real Inkling 2 BGEN: compare per-slot tokens and prove accepted suffixes."""
import os
import queue
import re
import subprocess
import sys
import threading
import time


MIN_THROUGHPUT_RATIO = 0.95


def run(exe, model, selected, lfm=False, *, qwen4=False, native_draft=False):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HERD_", "STRATA_"))}
    env.update(HERD_MODULES=selected, HERD_BATCH_COPY_TRACE="1")
    if lfm:
        prompt = list(range(1, 23))
        length = 8
        args = ["--window", "8", "--no-graphs"]
    elif qwen4:
        env["STRATA_GPU_EXPERTS"] = "600"
        cycle = [16, 11, 17, 11, 18, 11, 19, 11, 20, 11, 21, 11, 22, 11, 23, 11, 24, 11, 16, 15, 11]
        # An older long match offers a wrong separator after the first digit.
        prompt = cycle * 4 + [16, 13] + cycle[2:] + cycle
        length = 20
        args = ["--window", "4", "--vram-reserve-mib", "768", "--prompt-batch", "128"]
        if not native_draft:
            args.append("--no-draft")
    else:
        env["STRATA_GPU_EXPERTS"] = "1000"
        cycle = [149917, 157021, 161319, 220, 32329, 160581, 82, 150053, 149876, 161703, 153350, 13]
        prompt = [371] + cycle * 6 + cycle[:7] + [13] + cycle[8:] + cycle + cycle[:5]
        length = 32
        args = ["--window", "4", "--vram-reserve-mib", "768"]
    ids = ",".join(map(str, prompt))
    # Distinct repeated continuations per slot expose cross-sequence state.
    if qwen4:
        other_prompt = [16, 17, 18, 19, 20, 21, 22, 23, 24, 198] * 8
    elif lfm:
        other_prompt = prompt
    else:
        other_cycle = cycle[4:] + cycle[:4]
        other_prompt = ([371] + other_cycle * 6 + other_cycle[:7] + [13] + other_cycle[8:]
                        + other_cycle + other_cycle[:5])
    other = ",".join(map(str, other_prompt))
    p = subprocess.Popen([exe, "--model", model, "--serve", "--batch", "2", "--kv", "fp16",
                          "--max-context", "1024", "--lookup", "3", *args],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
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
        began = time.monotonic()
        p.stdin.write(f"BCO 1 {other}\nBGEN 0 {length} temperature=0 {ids}\nBGEN 1 {length} temperature=0 {other}\n")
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
                assert int(parts[2]) == len(tokens[slot]) == length and parts[3] == "length", parts
                done.add(slot)
        elapsed = time.monotonic() - began
        p.stdin.write("QUIT\n")
        p.stdin.close()
        assert p.wait(timeout=10) == 0, errors
        return tokens, errors, 2 * length / elapsed
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()


def main():
    lfm = sys.argv[2:] == ["lfm"]
    qwen4 = sys.argv[2:] == ["qwen4"]
    model_var = "HERD_BATCH_COPY_LFM_MODEL" if lfm else "HERD_BATCH_COPY_QWEN4_MODEL" if qwen4 else "HERD_BATCH_COPY_INK_MODEL"
    model = os.environ.get(model_var)
    if not model:
        print(f"set {model_var} to the model GGUF")
        return 77
    baseline, off_trace, base_speed = run(sys.argv[1], model, "none", lfm, qwen4=qwen4)
    actual, trace, speed = run(sys.argv[1], model, "batch-copy-draft", lfm, qwen4=qwen4)
    assert not any(line.startswith("[herd-batch-copy]") for line in off_trace), off_trace
    if not lfm:
        cache_re = r"cache set (\d+) experts fnv ([0-9a-f]{16})"
        base_cache = re.findall(cache_re, ''.join(off_trace))
        copy_cache = re.findall(cache_re, ''.join(trace))
        expected = '600' if qwen4 else '1000'
        assert len(base_cache) == len(copy_cache) == 1, (base_cache, copy_cache)
        assert base_cache == copy_cache and base_cache[0][0] == expected, (base_cache, copy_cache)
        print(f"BGEN fixed expert cache: {base_cache[0][0]} fnv {base_cache[0][1]}", flush=True)
    if lfm:
        assert any(re.search(r"active=2 .*offered=[1-9]\d* .*rewound=[1-9]", line) for line in trace), trace
    assert actual == baseline, (actual, baseline)
    if not lfm:
        assert baseline[0] != baseline[1], 'fixture did not distinguish the two slot continuations'
    assert any(re.search(r"active=2 .*offered=[1-9]\d* accepted=[1-9]", line) for line in trace), trace
    if not lfm:
        assert any(re.search(r"active=2 .*rewound=[1-9]", line) for line in trace), trace
        if qwen4:
            accepted = [int(mask, 16) for line in trace
                        for mask in re.findall(r"active=2 .*slots=3 offers=\w+ keeps=(\w+)", line)]
            assert any(mask & 3 for mask in accepted) and any(mask & 12 for mask in accepted), trace
            native, _, _ = run(sys.argv[1], model, "none", qwen4=True, native_draft=True)
            bypass, native_trace, _ = run(sys.argv[1], model, "batch-copy-draft", qwen4=True, native_draft=True)
            assert bypass == native, (native, bypass)
            assert any("bypass=native-drafter" in line for line in native_trace), native_trace
            assert not any("offered=" in line for line in native_trace), native_trace
        else:
            hits = {int(slot) for line in trace
                    for slot in re.findall(r"active=2 .*accepted=[1-9]\d* .* slot=(\d+)", line)}
            assert hits == {0, 1}, trace
        print(f"BGEN two slots: {base_speed:.2f} -> {speed:.2f} tok/s (admission through BDONE)")
        assert speed >= MIN_THROUGHPUT_RATIO * base_speed, (speed, base_speed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
