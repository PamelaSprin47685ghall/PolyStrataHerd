"""Exercise the module loader and orthogonal switches in the actual strata-poly image without loading weights."""

import os
import re
import subprocess
import sys


REQUIRED_COPY_SEAMS = (
    "batch-copy-draft.session",
    "batch-copy-draft.serve",
    "batch-copy-draft.step",
    "batch-copy-draft.alloc",
    "batch-copy-draft.generate",
    "batch-copy-draft.try_pop",
    "batch-copy-draft.pop_for",
    "batch-copy-draft.writing",
    "batch-copy-draft.parse_gen",
    "batch-copy-draft.verifier_alloc",
    "batch-copy-draft.stage",
    "batch-copy-draft.router",
    "batch-copy-draft.steps_guesses",
    "batch-copy-draft.seq_state",
)


def help_with(selection, extra_env=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HERD_", "STRATA_"))}
    env.update(HERD_MODULES=selection, HERD_SEAM_TRACE="1")
    if extra_env:
        env.update(extra_env)
    return subprocess.run([sys.argv[1], "--help"], env=env, capture_output=True, text=True, timeout=15)


def available_modules():
    probe = help_with("all", {"HERD_TQ_KV": "saw4k4v", "HERD_LEAP": "1"})
    if probe.returncode != 2:
        return set()
    mods = set(re.findall(r"module=([a-z0-9-]+)", probe.stderr))
    if "stable-checkpoint" in probe.stderr:
        mods.add("stable-checkpoint")
    return mods


def main():
    exe = sys.argv[1]
    assert exe
    plain = help_with("none")
    assert plain.returncode == 2 and plain.stdout == "", (plain.returncode, plain.stderr)
    assert "no seams in this image; nothing to install" in plain.stderr, plain.stderr
    plain_usage = plain.stderr[plain.stderr.index("usage:"):]

    avail = available_modules()

    # Constrained Combinatorial Testing: [name, modules, extra_env, expect_ok, required_substrings]
    cases = [
        # Error-prone fail-closed cases first: unknown single or mixed module names.
        ("reject_unknown_single", "batch-copy-draft-missing", {}, False, ("batch-copy-draft-missing",)),
        ("reject_unknown_in_combo", "batch-copy-draft,nonexistent-ortho", {}, False, ("nonexistent-ortho",)),
        # Baseline single-module & switch matrix (POD=1/0/off, NOCOPY=1, TRACE=1).
        ("copy_default", "batch-copy-draft", {}, True, REQUIRED_COPY_SEAMS),
        ("copy_pod_0", "batch-copy-draft", {"HERD_PREFILL_OVER_DECODE": "0"}, True, REQUIRED_COPY_SEAMS),
        ("copy_pod_off", "batch-copy-draft", {"HERD_PREFILL_OVER_DECODE": "off"}, True, REQUIRED_COPY_SEAMS),
        ("copy_pod_1_nocopy_trace", "batch-copy-draft",
         {"HERD_PREFILL_OVER_DECODE": "1", "HERD_BATCH_COPY_NOCOPY": "1", "HERD_BATCH_COPY_TRACE": "1"},
         True, REQUIRED_COPY_SEAMS),
    ]

    # Orthogonal multi-module subsets (filtered to modules compiled into this image).
    ortho_candidates = [
        ("ortho_grouped", ["grouped-moe", "batch-copy-draft"], {}, ()),
        ("ortho_leap_unset", ["leapquant-v3", "grouped-moe", "batch-copy-draft", "resident-trim", "stable-checkpoint"],
         {}, ("leapquant-v3: HERD_LEAP unset; 0 seams live",)),
        ("ortho_leap_active", ["leapquant-v3", "grouped-moe", "batch-copy-draft", "resident-trim", "stable-checkpoint"],
         {"HERD_LEAP": "1", "HERD_LEAP_RANK": "4", "HERD_LEAP_WINDOW": "4"}, ("resident-trim.trim",)),
        ("ortho_qwen4_full_stack",
         ["turboquant-kv", "leapquant-v3", "grouped-moe", "batch-copy-draft", "resident-trim", "stable-checkpoint"],
         {"HERD_TQ_KV": "saw4k4v", "HERD_BFLA": "1", "HERD_HACHI": "1", "HERD_LEAP": "1",
          "HERD_PREFILL_OVER_DECODE": "1", "HERD_YARN_FACTOR": "none"},
         ("resident-trim.trim",)),
    ]
    for name, mods, env_patch, extra_req in ortho_candidates:
        if all(m in avail for m in mods):
            cases.append((name, ",".join(mods), env_patch, True, REQUIRED_COPY_SEAMS + extra_req))

    for name, mods, env_patch, expect_ok, needles in cases:
        res = help_with(mods, env_patch)
        if not expect_ok:
            assert res.returncode != 2, (name, res.returncode, res.stderr)
            for needle in needles:
                assert needle in res.stderr, (name, needle, res.stderr)
            continue
        assert res.returncode == 2 and res.stdout == "", (name, res.returncode, res.stderr)
        assert "usage:" in res.stderr, (name, res.stderr)
        usage_tail = res.stderr[res.stderr.index("usage:"):]
        if "stable-checkpoint" in (mods or "").split(","):
            assert usage_tail.startswith(plain_usage), (name, "usage text diverged")
            rem = usage_tail[len(plain_usage):]
            assert rem in ("", "[herd] stable-checkpoint: live_blocks=0 parked_bytes=0\n"), (
                name, "unexpected trailing stderr after usage", rem
            )
        else:
            assert usage_tail == plain_usage, (name, "usage text diverged")
        for needle in needles:
            assert needle in res.stderr, (name, needle, res.stderr)


if __name__ == "__main__":
    main()
