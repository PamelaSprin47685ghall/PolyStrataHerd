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
    if layout != "none" and graph in ("eager", "graph"):
        for path, layer in (("decode", 0), ("qsa", 2)):
            assert f"Qwen4 {layout} compressed write+{path} layer={layer} rows=1 batch" in result.stderr, result
        assert f"Qwen4 {layout} compressed write+rows-decode layer=2 rows=2 batch" in result.stderr, result
    return [[float(v) for v in row.split()[1:]] for row in result.stdout.splitlines() if row.startswith("logits ")]


def parse_rows(stdout, prefix):
    return [[float(v) for v in row.split()[1:]] for row in stdout.splitlines() if row.startswith(prefix)]


def rel_l2(a, b):
    return max((sum((x - y) ** 2 for x, y in zip(r, s)) / max(sum(x * x for x in r), 1e-12)) ** .5
               for r, s in zip(a, b))


def run_raw(exe, model, modules, layout, mode, **switches):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HERD_", "STRATA_"))}
    env.update(HERD_MODULES=modules, HERD_TQ_KV=layout, HERD_SEAM_TRACE="1", **switches)
    result = subprocess.run([exe, str(model), mode, "native" if layout == "none" else "compressed"],
                            env=env, text=True, capture_output=True, timeout=8)
    assert result.returncode == 0 and "Qwen4 slot state PASS" in result.stdout, (mode, modules, layout, result)
    return result


def regression_matrix(exe, model, has_yarn):
    hachi_common = dict(HERD_HACHI="1", HERD_HACHI_MIN_KEYS="128", HERD_HACHI_SINK="16",
                        HERD_HACHI_RECENT="32", HERD_HACHI_RANK="8")
    bfla_common = dict(HERD_BFLA="1", HERD_BFLA_MIN_KEYS="256", HERD_BFLA_RATIO="0.25",
                       HERD_BFLA_SINK="0", HERD_BFLA_RECENT="1", HERD_BFLA_TAIL="0")

    # Constrained Combinatorial Testing (error-prone subsets of 2^N first):
    # [name, modules, layout, mode, switches, check_eval_vs_batch, check_active_hachi]
    cases = [
        ("hachi_cohort_unset_eb", "turboquant-kv,leapquant-v3,batch-copy-draft,grouped-moe",
         "saw4k4v", "hachi-cohort-eb", {**hachi_common, "HERD_LEAP": "1"}, False, False),
        ("rewind_bfla_hachi", "turboquant-kv", "saw4k4v", "rewind-ext",
         {**hachi_common, **bfla_common, "HERD_BFLA_RECENT": "0", "HERD_HACHI_EB_RATIO": "0.25"},
         False, False),
        ("hachi_batch_graph_unset_eb", "turboquant-kv,leapquant-v3,batch-copy-draft,grouped-moe",
         "saw4k4v", "hachi-batch-graph", {**hachi_common, "HERD_LEAP": "1"}, True, True),
        ("hachi_batch_graph_no_bcd", "turboquant-kv,leapquant-v3",
         "saw4k4v", "hachi-batch-graph", {**hachi_common, "HERD_LEAP": "1", "HERD_HACHI_EB_RATIO": "0.75"},
         True, True),
        ("hachi_bfla_batch_turbo4k3v_graph", "turboquant-kv,leapquant-v3,batch-copy-draft,grouped-moe",
         "turbo4k3v", "hachi-batch-graph", {**hachi_common, **bfla_common, "HERD_LEAP": "1",
                                            "HERD_HACHI_EB_RATIO": "0.25"}, True, True),
    ]
    base_hachi_off = parse_rows(
        run_raw(exe, model, "turboquant-kv", "saw4k4v", "hachi-batch-eager").stdout, "logits ")

    failures = []
    for name, modules, layout, mode, sw, check_batch, check_active in cases:
        try:
            res = run_raw(exe, model, modules, layout, mode, **sw)
            logits = parse_rows(res.stdout, "logits ")
            if check_active and layout == "saw4k4v":
                hachi_delta = rel_l2(base_hachi_off, logits)
                assert hachi_delta > 1e-5, (name, "hachi never engaged in batch graph", hachi_delta)
            if check_batch:
                batch_slot0 = logits[0::2]
                eval_slot0 = parse_rows(res.stdout, "eval_logits ")
                assert len(batch_slot0) == len(eval_slot0) == 4, (name, len(batch_slot0), len(eval_slot0))
                assert rel_l2(eval_slot0, batch_slot0) <= 5e-5, (
                    name, "eval_vs_batch", rel_l2(eval_slot0, batch_slot0))
                eager_res = run_raw(exe, model, modules, layout, "hachi-batch-eager", **sw)
                assert rel_l2(parse_rows(eager_res.stdout, "logits "), logits) <= 5e-5, (
                    name, "eager_vs_graph", rel_l2(parse_rows(eager_res.stdout, "logits "), logits))
        except Exception as exc:
            failures.append((name, repr(exc)))

    if has_yarn:
        y = {"HERD_YARN_FACTOR": "4", "HERD_YARN_EXT_FACTOR": "0"}
        yarn_hachi = {**hachi_common, "HERD_HACHI_EB_RATIO": "0.25", **y}
        try:
            ref = parse_rows(run_raw(exe, model, "yarn-rope,turboquant-kv", "saw4k4v",
                                     "yarn-hachi-eager", **y).stdout, "logits ")
            cand = parse_rows(run_raw(exe, model, "yarn-rope,turboquant-kv", "saw4k4v",
                                      "yarn-hachi-graph", **yarn_hachi).stdout, "logits ")
            no_yarn = parse_rows(run_raw(exe, model, "turboquant-kv", "saw4k4v", "yarn-hachi-eager",
                                         **{**hachi_common, "HERD_HACHI_EB_RATIO": "0.25"}).stdout, "logits ")
            eager = parse_rows(run_raw(exe, model, "yarn-rope,turboquant-kv", "saw4k4v",
                                       "yarn-hachi-eager", **yarn_hachi).stdout, "logits ")
            err_vs_yarn = rel_l2(ref, cand)
            err_vs_noyarn = rel_l2(no_yarn, cand)
            assert err_vs_yarn <= 0.03 and err_vs_yarn < err_vs_noyarn * 0.25, (
                "saw4k4v", err_vs_yarn, err_vs_noyarn)
            assert rel_l2(eager, cand) <= 4e-4, ("saw4k4v", rel_l2(eager, cand))
        except Exception as exc:
            failures.append(("yarn_hachi_saw4k4v_graph", repr(exc)))

    assert not failures, "CUDA Qwen4 CCT failures:\n" + "\n".join(f"  - {n}: {e}" for n, e in failures)


def run_hachi_saw4(exe, model, spec, batch, graphs, max_ctx, modules, layout="saw4k4v", **switches):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HERD_", "STRATA_"))}
    env.update(HERD_MODULES=modules, HERD_TQ_KV=layout, HERD_SEAM_TRACE="1", **switches)
    result = subprocess.run(
        [exe, str(model), "hachi-saw4", "compressed", spec, str(batch), str(int(graphs)), str(max_ctx)],
        env=env, text=True, capture_output=True, timeout=10)
    assert result.returncode == 0 and "Qwen4 slot state PASS" in result.stdout, (layout, spec, batch, graphs, result)
    return result


def parse_seals(stderr):
    seals = {}
    for line in stderr.splitlines():
        if not line.startswith("[herd-hachi] CUDA Qwen4 seal "):
            continue
        kv = dict(part.split("=", 1) for part in line.split()[4:] if "=" in part)
        seals[int(kv["layer"])] = {
            "middle": int(kv["middle"]),
            "kept": int(kv["kept"]),
            "obs": int(kv["obs"]),
        }
    return seals


def hachi_saw4_invariants_matrix(exe, tmp, has_yarn=False):
    hachi_base = dict(HERD_HACHI="1", HERD_HACHI_MIN_KEYS="128", HERD_HACHI_SINK="16",
                      HERD_HACHI_RECENT="32", HERD_HACHI_RANK="8")
    bfla_base = dict(HERD_BFLA="1", HERD_BFLA_MIN_KEYS="256", HERD_BFLA_RATIO="0.25",
                     HERD_BFLA_SINK="0", HERD_BFLA_RECENT="1", HERD_BFLA_TAIL="0")
    yarn_base = dict(HERD_YARN_FACTOR="4", HERD_YARN_EXT_FACTOR="0")
    m16 = Path(tmp) / "qwen4-hs-top16.gguf"
    m160 = Path(tmp) / "qwen4-hs-top160.gguf"
    qwen4_model(m16, 4, mixed_state=True, top_k=16)
    qwen4_model(m160, 4, mixed_state=True, top_k=160)  # dense_limit=163 > min_seal=128

    full_mods = "turboquant-kv,leapquant-v3,batch-copy-draft,grouped-moe" + (",yarn-rope" if has_yarn else "")
    full_sw = {**hachi_base, **bfla_base, "HERD_LEAP": "1", **(yarn_base if has_yarn else {})}

    # Ordered N=7 constrained combinatorial matrix (most error-prone first):
    # (name, layout, model, spec, batch, graphs, max_ctx, modules, sw, checks)
    cases = [
        # Error-prone adversarial orthogonal combinations first:
        ("saw4_batch_inplace_restore_graph", "saw4k4v", m16, "batch_inplace_restore", 2, True, 512,
         full_mods, {**full_sw, "HERD_HACHI_EB_RATIO": "0.25"},
         dict(need_visits=(0,), cmp_eager=True, cmp_nohachi_delta=1e-5)),
        ("turbo4k3v_batch_inplace_restore_graph", "turbo4k3v", m16, "batch_inplace_restore", 2, True, 512,
         full_mods, {**full_sw, "HERD_HACHI_EB_RATIO": "0.25"},
         dict(need_visits=(0,), cmp_eager=True)),
        ("saw4_batch_asym_seal_full_stack", "saw4k4v", m16, "batch_asym_seal", 2, True, 512,
         full_mods, {**full_sw, "HERD_HACHI_EB_RATIO": "0.25"},
         dict(need_visits=(0,), cmp_eager=True, cmp_eval_slot0=True, cmp_nohachi_delta=1e-5)),
        ("turbo3v_batch_asym_qsa_graph", "turbo3v", m160, "batch_asym_qsa", 2, True, 1024,
         "turboquant-kv,leapquant-v3,batch-copy-draft,grouped-moe",
         {**hachi_base, **bfla_base, "HERD_LEAP": "1", "HERD_HACHI_EB_RATIO": "0.25"},
         dict(need_visits=(0,), cmp_eager=True)),
        ("saw4_batch_asym_img_hachi_graph", "saw4k4v", m16, "batch_asym_img_hachi", 2, True, 512,
         "turboquant-kv,leapquant-v3,batch-copy-draft,grouped-moe",
         {**hachi_base, "HERD_LEAP": "1", "HERD_HACHI_EB_RATIO": "0.25"},
         dict(need_visits=(0,), cmp_eager=True, cmp_eval_slot1=True)),
        ("saw4_window_keep1_cross_full_stack", "saw4k4v", m16, "window_keep1_cross", 0, True, 512,
         full_mods, {**full_sw, "HERD_HACHI_EB_RATIO": "0.25"},
         dict(need_visits=(0,), cmp_eager=True)),
        ("turbo4k3v_qsa_cross_full_stack", "turbo4k3v", m160, "qsa_cross", 0, True, 1024,
         full_mods, {**full_sw, "HERD_HACHI_EB_RATIO": "0.25"},
         dict(need_visits=(0, 2), cmp_eager=True)),
        # Baseline covered invariants:
        ("split_obs_adaptive", "saw4k4v", m16, "split_obs", 0, False, 512, "turboquant-kv",
         hachi_base, dict(need_obs=True, max_eb_ratio=0.55, need_visits=(0,))),
        ("qsa_cross_graph", "saw4k4v", m160, "qsa_cross", 0, True, 1024, "turboquant-kv",
         {**hachi_base, "HERD_HACHI_EB_RATIO": "0.25"},
         dict(need_visits=(0, 2), cmp_eager=True, cmp_nohachi=0.05)),
        ("batch_cross_seal_graph_no_bcd", "saw4k4v", m16, "batch_cross", 2, True, 512,
         "turboquant-kv,leapquant-v3",
         {**hachi_base, "HERD_LEAP": "1", "HERD_HACHI_EB_RATIO": "0.25"},
         dict(need_visits=(0,), cmp_eager=True, cmp_nohachi_delta=1e-5)),
        ("batch_cross_seal_graph_with_bcd", "saw4k4v", m16, "batch_cross", 2, True, 512,
         "turboquant-kv,leapquant-v3,batch-copy-draft,grouped-moe",
         {**hachi_base, "HERD_LEAP": "1"},
         dict(need_visits=(0,), cmp_eager=True, cmp_nohachi_delta=1e-5)),
        ("batch_stagger_asym_graph", "saw4k4v", m16, "batch_stagger", 2, True, 512,
         "turboquant-kv,leapquant-v3,batch-copy-draft,grouped-moe",
         {**hachi_base, "HERD_LEAP": "1", "HERD_HACHI_EB_RATIO": "0.25"},
         dict(need_visits=(0,), cmp_eager=True, cmp_eval_slot0=True, cmp_nohachi_delta=1e-5)),
        ("graph_window_loadstate", "saw4k4v", m16, "window_loadstate", 0, True, 512, "turboquant-kv",
         {**hachi_base, "HERD_HACHI_EB_RATIO": "0.25"},
         dict(need_visits=(0,), cmp_eager=True)),
        ("sealed_partial_restore_copy", "saw4k4v", m16, "partial_copy", 2, True, 512, "turboquant-kv",
         {**hachi_base, "HERD_HACHI_EB_RATIO": "0.25"},
         dict(need_visits=(0,), cmp_eager=True)),
    ]

    failures = []
    nohachi_cache = {}
    for name, layout, model, spec, batch, graphs, max_ctx, modules, sw, chk in cases:
        try:
            res = run_hachi_saw4(exe, model, spec, batch, graphs, max_ctx, modules, layout=layout, **sw)
            logits = parse_rows(res.stdout, "logits ")
            seals = parse_seals(res.stderr)
            for layer in chk.get("need_visits", ()):
                assert f"HachiWare CUDA V2 Qwen4 attention visit={layer} layer={layer}" in res.stderr, (
                    f"missing Hachi visit={layer} in stderr")
            if chk.get("need_obs"):
                assert 0 in seals and seals[0]["obs"] > 0, ("dropped cached obs across split eval", seals)
            if "max_eb_ratio" in chk:
                assert 0 in seals and seals[0]["middle"] > 0, ("missing seal trace", seals)
                ratio = seals[0]["kept"] / seals[0]["middle"]
                assert ratio <= chk["max_eb_ratio"], (
                    f"default eb_keep_ratio overridden: kept={seals[0]['kept']}/{seals[0]['middle']} ({ratio:.3f})")
            if chk.get("cmp_eager"):
                eager = run_hachi_saw4(exe, model, spec, batch, False, max_ctx, modules, layout=layout, **sw)
                eager_logits = parse_rows(eager.stdout, "logits ")
                assert len(eager_logits) == len(logits), (len(eager_logits), len(logits))
                err = rel_l2(eager_logits, logits)
                assert err <= 5e-4, ("eager vs graph diverged", err)
                for layer in chk.get("need_visits", ()):
                    assert f"HachiWare CUDA V2 Qwen4 attention visit={layer} layer={layer}" in eager.stderr, (
                        f"eager missing visit={layer}")
            if chk.get("cmp_eval_slot0"):
                slot0 = logits[0::2]
                ev0 = parse_rows(res.stdout, "eval_logits ")
                assert len(slot0) == len(ev0) == 4, (len(slot0), len(ev0))
                assert rel_l2(ev0, slot0) <= 5e-5, ("eval vs stagger batch diverged", rel_l2(ev0, slot0))
            if chk.get("cmp_eval_slot1"):
                slot1 = logits[1::2]
                ev1 = parse_rows(res.stdout, "eval_logits ")
                assert len(slot1) == len(ev1) == 4, (len(slot1), len(ev1))
                assert rel_l2(ev1, slot1) <= 5e-5, ("eval vs slot1 batch diverged", rel_l2(ev1, slot1))
            if "cmp_nohachi" in chk or "cmp_nohachi_delta" in chk:
                ck = (str(model), layout, spec, batch, max_ctx)
                if ck not in nohachi_cache:
                    nohachi_cache[ck] = parse_rows(
                        run_hachi_saw4(exe, model, spec, batch, False, max_ctx, "turboquant-kv", layout=layout).stdout,
                        "logits ")
                delta = rel_l2(nohachi_cache[ck], logits)
                if "cmp_nohachi_delta" in chk:
                    assert delta > chk["cmp_nohachi_delta"], ("Hachi never changed logits / never engaged", delta)
                if "cmp_nohachi" in chk:
                    assert delta <= chk["cmp_nohachi"], ("Hachi diverged beyond tolerance vs SAW4", delta)
        except Exception as exc:
            failures.append((name, repr(exc)))

    assert not failures, "Qwen4+Hachi+SAW4 invariant failures:\n" + "\n".join(
        f"  - {n}: {e}" for n, e in failures)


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

        model_cross = Path(d) / "cold-vmm-cross.gguf"
        qwen4_model(model_cross, 4, mixed_state=True, top_k=10240)
        vmm_cases = [
            ("vmm_punched_decode_window", model, "vmm_window", 8448, (0,)),
            ("vmm_cross_qsa_after_seal", model_cross, "vmm_qsa_cross", 12288, (0, 2)),
        ]
        for name, mpath, spec, max_ctx, need_layers in vmm_cases:
            pair = {}
            for setting in ("0", "1"):
                res = run_hachi_saw4(exe, mpath, spec, 0, False, max_ctx, "turboquant-kv",
                                     HERD_HACHI="1", HERD_HACHI_MIN_KEYS="8192", HERD_HACHI_SINK="16",
                                     HERD_HACHI_RECENT="32", HERD_HACHI_RANK="8", HERD_HACHI_EB_RATIO="0.25",
                                     HERD_HACHI_AUTO_ROUTE="0", HERD_QWEN4_HACHI_VMM=setting)
                rel = [l for l in res.stderr.splitlines() if "Qwen4 VMM cold KV released" in l]
                assert bool(rel) == (setting == "1"), (name, setting, rel, res.stderr)
                for layer in need_layers:
                    assert f"HachiWare CUDA V2 Qwen4 attention visit={layer} layer={layer}" in res.stderr, (
                        name, setting, layer)
                pair[setting] = parse_rows(res.stdout, "logits ")
            assert len(pair["0"]) == len(pair["1"]) >= 6
            assert max(abs(x - y) for a, b in zip(pair["0"], pair["1"]) for x, y in zip(a, b)) < 4e-4, name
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
        dense_model = Path(tmp) / "qwen4-dense-ext.gguf"
        qwen4_model(dense_model, 4, mixed_state=True, top_k=1024)
        regression_matrix(exe, dense_model, len(sys.argv) > 2)
        hachi_saw4_invariants_matrix(exe, tmp, len(sys.argv) > 2)
    print("Qwen4: visual prefix, partial archive, staggered batch, rollback, graph and LeapQuant state")


if __name__ == "__main__":
    if len(sys.argv)>2 and sys.argv[2]=="--cold-vmm":
        cold_vmm(sys.argv[1])
    else:
        main(sys.argv[1])
