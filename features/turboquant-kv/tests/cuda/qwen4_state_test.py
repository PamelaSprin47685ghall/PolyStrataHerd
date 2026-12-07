#!/usr/bin/env python3
import os
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cuda_model_paths import LAYOUTS, qwen4_model


def run(exe, model, modules, layout, graph, **switches):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HERD_", "STRATA_"))}
    env.update(HERD_MODULES=modules, HERD_TQ_KV=layout, HERD_SEAM_TRACE="1", **switches)
    result = subprocess.run([exe, model, graph, "native" if layout == "none" else "compressed"],
                            env=env, text=True, capture_output=True, timeout=6)
    assert result.returncode == 0 and "Qwen4 slot state PASS" in result.stdout, result
    if layout != "none":
        for path, layer in (("decode", 0), ("qsa", 2)):
            assert f"Qwen4 {layout} compressed write+{path} layer={layer} rows=1 batch" in result.stderr, result
        assert f"Qwen4 {layout} compressed write+rows-decode layer=2 rows=2 batch" in result.stderr, result
    return [[float(v) for v in row.split()[1:]] for row in result.stdout.splitlines() if row.startswith("logits ")]


def cold_vmm(exe):
    with tempfile.TemporaryDirectory(dir=".") as d:
        model = Path(d) / "cold-vmm.gguf"
        qwen4_model(model, 4, mixed_state=True, top_k=8192)
        env = {k: v for k, v in os.environ.items() if not k.startswith(("HERD_", "STRATA_"))}
        env.update(HERD_MODULES="turboquant-kv", HERD_TQ_KV="saw4k4v", HERD_SEAM_TRACE="1",
                   HERD_HACHI="1", HERD_HACHI_MIN_KEYS="8192", HERD_HACHI_SINK="16",
                   HERD_HACHI_RECENT="32", HERD_HACHI_RANK="8", HERD_HACHI_EB_RATIO="0.125",
                   HERD_HACHI_AUTO_ROUTE="0")
        outputs = []
        for setting in ("0", "1"):
            result = subprocess.run([exe, model, "cold-vmm", "compressed"], text=True, capture_output=True,
                                    env=dict(env, HERD_QWEN4_HACHI_VMM=setting), timeout=7)
            assert result.returncode == 0, result
            released = [line for line in result.stderr.splitlines() if "Qwen4 VMM cold KV released" in line]
            assert bool(released) == (setting == "1"), result
            for line in released:
                fields = line.split()
                assert int(fields[6]) > int(fields[-2]), line
                print(line)
            outputs.append([[float(x) for x in line.split()[1:]] for line in result.stdout.splitlines()
                            if line.startswith("logits ")])
        assert len(outputs[0]) == len(outputs[1]) == 9
        assert max(abs(x-y) for a,b in zip(*outputs) for x,y in zip(a,b)) < 4e-4
        print("Qwen4 Hachi VMM: freed physical pages, byte-exact archive, QSA transition and reset agree")


def main(exe):
    with tempfile.TemporaryDirectory() as tmp:
        model = Path(tmp) / "qwen4-mixed-state.gguf"
        qwen4_model(model, 4, mixed_state=True)
        native = run(exe, model, "none", "none", "eager")
        assert len(native) == 10
        for layout in LAYOUTS:
            eager = run(exe, model, "turboquant-kv", layout, "eager")
            graph = run(exe, model, "turboquant-kv", layout, "graph")
            leap = run(exe, model, "turboquant-kv,leapquant-v3", layout, "graph", HERD_LEAP="1")
            assert len(eager) == len(graph) == len(leap) == len(native)
            for i, (n, e, g, l) in enumerate(zip(native, eager, graph, leap)):
                # Quantization is approximate, but replay and Leap's compact
                # state must be much closer than either layout is to native KV.
                for name, a, b, bound in (("native", n, e, .008), ("graph", e, g, 5e-6),
                                          ("Leap", g, l, 5e-5)):
                    error = (sum((x - y)**2 for x, y in zip(a, b)) / sum(x*x for x in a)) ** .5
                    assert error <= bound, (layout, name, i, error)
        if len(sys.argv) > 2:
            y = {"HERD_YARN_FACTOR": "4", "HERD_YARN_EXT_FACTOR": "0"}
            off = run(exe, model, "yarn-rope", "none", "eager")
            assert all(abs(x - n) < 1e-6 for a, b in zip(off, native) for x, n in zip(a, b))
            for layout in ("none", "saw4k4v"):
                modules = "yarn-rope" if layout == "none" else "yarn-rope,turboquant-kv"
                off = run(exe, model, modules, layout, "eager")
                eager = run(exe, model, modules, layout, "eager", **y)
                graph = run(exe, model, modules, layout, "graph", **y)
                assert len(off) == len(eager) == len(graph) == len(native)
                assert any(abs(x - n) > 1e-5 for a, b in zip(eager, off) for x, n in zip(a, b))
                assert all(abs(x - g) < 4e-4 for a, b in zip(eager, graph) for x, g in zip(a, b))
    print("Qwen4: visual prefix, partial archive, staggered batch, rollback, graph and LeapQuant state")


if __name__ == "__main__":
    if len(sys.argv)>2 and sys.argv[2]=="--cold-vmm":
        cold_vmm(sys.argv[1])
    else:
        main(sys.argv[1])
