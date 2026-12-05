#!/usr/bin/env python3
"""Build/run only the standalone SAW4 cohort probe using a configured wip-sage build.

Uses existing upstream objects (including the real Engine and Qwen35), and
compiles current TurboQuant/YaRN sources into a temporary directory. Does not
build or relink the product. Requires the native RX 6800 ROCm 10.2 build.
"""

import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[3]
LOCK = "/tmp/polystrata-wip-sage-gpu.lock"
ROCM = Path("/opt/rocm/core-10.2")


def run(build, tmp):
    db = json.loads((build / "compile_commands.json").read_text())
    objects = {(Path(c["directory"]) / c["output"]).resolve(): c for c in db}
    # Use the configured ABI/link order, but remove every other feature and the
    # product's main. Keep the existing pinned upstream objects and libraries,
    # including the pool implementation required by the pinned Spill object.
    raw = subprocess.check_output(
        ["ninja", "-t", "commands", "upstream/strata-poly"], cwd=build, text=True
    ).splitlines()[-1]
    command = shlex.split(raw)
    if command[:2] != [":", "&&"] or command[-2:] != ["&&", ":"]:
        raise ValueError("unexpected upstream Ninja link command")
    command = command[2:-2]
    binary = tmp / "saw4-yarn-engine-probe"
    command[command.index("-o") + 1] = str(binary)
    core = "features/core/CMakeFiles/herd_core.dir/"
    tq = "features/turboquant-kv/CMakeFiles/herd_feature_turboquant-kv.dir/"
    yarn = "features/yarn-rope/CMakeFiles/herd_feature_yarn-rope.dir/"
    compile_jobs = []

    def compile_as(obj, source=None, extra=()):
        c = objects[(build / obj).resolve()]
        args = shlex.split(c["command"])
        out = tmp / f"{len(compile_jobs)}.o"
        args[args.index("-o") + 1] = str(out)
        if source is not None:
            args[args.index(c["file"])] = str(source)
        compile_jobs.append((args + list(extra), c["directory"]))
        return str(out)

    link = []
    for arg in command:
        if arg.endswith("/src/poly/main.cpp.o"):
            link.append(compile_as(tq + "src/seams.cpp.o", Path(__file__).with_name("saw4_yarn_engine_probe.cpp")))
        elif arg.startswith(core) and arg.endswith(".o"):
            link.append(compile_as(arg, extra=("-DHERD_NO_AUTOLOAD=1",)))
        elif arg.startswith((tq, yarn)) and arg.endswith(".o"):
            link.append(compile_as(arg))
        elif arg.endswith("/herd_feature_stable-checkpoint.dir/src/pool.cpp.o") or not (
            arg.startswith("features/") and arg.endswith(".o")
        ):
            if arg.endswith(".o") and not (build / arg).is_file():
                raise FileNotFoundError(f"missing existing upstream object: {arg}; no product build permitted")
            link.append(arg)
    link.append("-Wl,--wrap=hipLaunchKernel")
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(lambda job: subprocess.run(job[0], cwd=job[1], check=True), compile_jobs))
    subprocess.run(link, cwd=build, check=True)
    for mode in ("replay", "forced", "no-yarn"):
        subprocess.run([binary, mode], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=ROOT / "build/wip-sage")
    parser.add_argument("--_locked", type=Path, help=argparse.SUPPRESS)
    opts = parser.parse_args()
    if opts._locked:
        run(opts.build, opts._locked)
        return
    env = {k: v for k, v in os.environ.items() if not k.startswith("HERD_") and k not in (
        "STRATA_POLY_RECORD_FAIL", "STRATA_POLY_RECORD_DROP", "STRATA_POLY_STEP_RECORD_FAIL",
    )}
    env.update(ROCM_PATH=str(ROCM), PATH=f"{ROCM / 'bin'}:{env.get('PATH', '')}",
               LD_LIBRARY_PATH=f"{ROCM / 'lib'}:{env.get('LD_LIBRARY_PATH', '')}")
    with tempfile.TemporaryDirectory(prefix="saw4-yarn-engine-") as tmp:
        subprocess.run(["/usr/bin/flock", "-o", LOCK, sys.executable, __file__, "--build",
                        str(opts.build.resolve()), "--_locked", tmp], env=env, check=True)


if __name__ == "__main__":
    main()
