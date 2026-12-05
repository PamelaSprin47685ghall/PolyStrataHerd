"""Check real CLI module selection before model load or CUDA initialization."""

import os
import resource
import signal
import subprocess
import sys


resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
base = {k: v for k, v in os.environ.items() if not k.startswith(("HERD_", "STRATA_", "CUDA_INJECTION"))}


def help_with(spec, layout):
    env = dict(base, HERD_MODULES=spec, HERD_SEAM_TRACE="1")
    if layout is not None:
        env["HERD_TQ_KV"] = layout
    result = subprocess.run([sys.argv[1], "--help"], env=env, text=True, capture_output=True, timeout=5)
    print(f"{spec!r} layout={layout!r} exit={result.returncode}", flush=True)
    return result


q8 = "inkling-q8-kv"
tq = "turboquant-kv"
for spec in (f"{q8},{tq}", f"{tq},{q8}", f"none,+{q8},+{tq}"):
    for layout in ("saw4k4v", "turbo4k3v"):
        p = help_with(spec, layout)
        print(p.stderr, end="")
        assert p.returncode == -signal.SIGABRT, p
        assert f"{q8} conflicts with {tq} (HERD_TQ_KV={layout})" in p.stderr, p
        assert "DobbyHook failed" not in p.stderr and "seam(s) live" not in p.stderr, p

for spec, layout in (
    (f"{q8},{tq}", None),
    (f"{q8},{tq}", ""),
    (f"{q8},{tq}", "none"),
    (f"{q8},{tq},-{tq}", "saw4k4v"),
    (tq, "saw4k4v"),
    ("none", "saw4k4v"),
):
    p = help_with(spec, layout)
    assert p.returncode >= 0 and "usage: strata-poly" in p.stderr, p
    assert "conflicts with" not in p.stderr and "DobbyHook failed" not in p.stderr, p
    assert ("module=inkling-q8-kv" in p.stderr) == spec.startswith(q8), p
    assert ("module=turboquant-kv" in p.stderr) == (spec == tq), p
