"""Inkling DSpark with fixed partial expert residency and a target-only reference."""
import os
from pathlib import Path
import re
import subprocess
import sys


# Inkling's own tokenizer: "The capital of France is". London/Paris are not
# interchangeable fixtures, and using Qwen token IDs here tests another prompt.
PROMPT = "371,151451,149879,151194,149884"
PARIS = 152717
MIN_COMPACT_Q8_SPEED = 0.95
MAX_COMPACT_NATIVE_BYTES = 0.60
MAX_ACCEPTANCE_DROP = 0.10


def main():
    variables = ["HERD_BATCH_COPY_INK_MODEL", "HERD_DSPARK_Q8_MODEL", "HERD_DSPARK_Q4KM_MODEL"]
    if not all(os.getenv(key) for key in variables):
        print("set " + ", ".join(variables))
        return 77
    model, q8, compact = (Path(os.environ[key]) for key in variables)
    empty = {k: v for k, v in os.environ.items() if not k.startswith(("HERD_", "STRATA_"))}
    common = [sys.argv[1], "--model", model, "--max-context", "512", "--prompt-batch", "128",
              "--vram-reserve-mib", "768", "--tokens", PROMPT, "--max-new", "48", "--lookup", "0", "--kv", "q8_0"]
    empty.update(STRATA_GPU_EXPERTS="1000", HERD_DSPARK_TRACE="1", HERD_BATCH_COPY_TRACE="1")

    def run(modules, *args, partial=False):
        env = dict(empty, HERD_MODULES=modules, HERD_DSPARK_PARTIAL=str(int(partial)))
        result = subprocess.run(common + list(args), env=env, text=True, capture_output=True, timeout=14)
        assert result.returncode == 0, (result.stdout, result.stderr)
        tokens = [int(x) for x in result.stdout.strip().split(",")]
        stats = re.search(r"generated 48 tokens ([\d.]+) tok/s.* (\d+) of (\d+) guessed", result.stderr)
        fingerprint = re.search(r"cache set 1000 experts fnv ([0-9a-f]+)", result.stderr)
        assert stats and fingerprint, result.stderr
        speed, right, guesses = stats.groups()
        return tokens, float(speed), int(right), int(guesses), fingerprint[1], result.stderr

    base = run("none", "--window", "1", "--no-draft")
    assert base[0][0] == PARIS and len(base[0]) == 48, base[0]
    native = run("none", "--draft-model", q8)
    stock = run("dspark-q4km", "--draft-model", q8)
    assert stock[0] == native[0] == base[0], (stock[0], native[0], base[0])
    assert "[herd-dspark]" not in stock[-1], stock[-1]
    reference = run("dspark-q4km", "--draft-model", q8, partial=True)
    assert reference[0] == base[0], (reference[0], base[0])
    assert "[herd-dspark] resident=1000/3072" in reference[-1] and "compact=1" not in reference[-1], reference[-1]
    packed = run("dspark-q4km,batch-copy-draft", "--draft-model", compact, "--batch", "2", partial=True)
    assert "runs one sequence with --draft-model: --batch 2 is not used" in packed[-1], packed[-1]
    assert "[herd-batch-copy]" not in packed[-1], packed[-1]
    assert "[herd-dspark] compact=1" in packed[-1], packed[-1]
    windows = [tuple(map(int, row)) for row in re.findall(
        r"\[herd-dspark\] resident=(\d+)/(\d+) offered=(\d+) accepted=(\d+) rewound=(\d+)", packed[-1])]
    assert windows and all(0 < cached < total and a + r == n for cached, total, n, a, r in windows), packed[-1]
    assert any(a > 0 for _, _, _, a, _ in windows) and any(r > 0 for _, _, _, _, r in windows), packed[-1]
    assert packed[0] == base[0], (packed[0], base[0])
    assert len({arm[4] for arm in (base, native, stock, reference, packed)}) == 1, (base[4], native[4], stock[4], reference[4], packed[4])
    assert native[3] > 0 and reference[3] > 0 and packed[3] > 0, (native[-1], reference[-1], packed[-1])
    assert packed[2] / packed[3] >= reference[2] / reference[3] - MAX_ACCEPTANCE_DROP
    assert compact.stat().st_size <= MAX_COMPACT_NATIVE_BYTES * q8.stat().st_size
    print(f"prompt {PROMPT}; experts 1000/3072 fnv {packed[4]}; "
          f"greedy exact 48/48; rewind windows {sum(r > 0 for _, _, _, _, r in windows)}; "
          f"target {base[1]:.2f}, native Q8 {native[1]:.2f} ({native[2]}/{native[3]}), "
          f"target/native-Q8 {base[1] / native[1]:.4f}x; "
          f"partial Q8 {reference[1]:.2f} ({reference[2]}/{reference[3]}), "
          f"partial Q4_K_M {packed[1]:.2f} ({packed[2]}/{packed[3]}) tok/s, "
          f"Q4_K_M/partial-Q8 {packed[1] / reference[1]:.4f}x", flush=True)
    assert packed[1] >= MIN_COMPACT_Q8_SPEED * reference[1], (packed[1], reference[1])
    return 0


if __name__ == "__main__":
    sys.exit(main())
