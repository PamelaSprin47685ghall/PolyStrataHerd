"""Exercise the CUDA product seams with tiny, deterministic GGUF inputs."""

import math
import os
from pathlib import Path
import resource
import struct
import subprocess
import sys
import tempfile


def text(value):
    value = value.encode()
    return struct.pack("<Q", len(value)) + value


def field(value):
    if isinstance(value, str):
        return struct.pack("<I", 8) + text(value)
    if isinstance(value, list):
        return struct.pack("<IIQ", 9, 4, len(value)) + struct.pack(f"<{len(value)}I", *value)
    if isinstance(value, float):
        return struct.pack("<If", 6, value)
    return struct.pack("<II", 4, value)


def write_model(path, arch, embd, layers, geometry, tensors=(), global_metadata=None):
    metadata = {"block_count": layers, "embedding_length": embd, "vocab_size": 8,
                "attention.layer_norm_rms_epsilon": 1e-5, "expert_count": 1,
                "expert_used_count": 1, "expert_feed_forward_length": 32,
                "attention.head_count": 1, "rope.freq_base": 10000., **geometry}
    metadata = {"general.architecture": arch, **{f"{arch}.{k}": v for k, v in metadata.items()},
                **(global_metadata or {})}
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(metadata)))
    for key, value in metadata.items():
        header.extend(text(key) + field(value))
    data = bytearray()
    for name, shape, dtype, payload in tensors:
        data.extend(bytes(-len(data) % 32))
        header.extend(text(name) + struct.pack(f"<I{len(shape)}QIQ", len(shape), *shape, dtype, len(data)))
        data.extend(payload)
    path.write_bytes(header + bytes(-len(header) % 32) + data)


def sage_model(path):
    dim = 256
    weights = []

    def floats(name, shape, values):
        weights.append((name, shape, 0, b"".join(struct.pack("<f", x) for x in values)))

    # Nonzero attention and residuals make broken reads visible in the logits.
    floats("token_embd.weight", (dim, 8), (1.0 if d == t else (d % 7 - 3) * .02
                                          for t in range(8) for d in range(dim)))
    floats("output_norm.weight", (dim,), [1.] * dim)
    for name in ("attn_norm", "post_attention_norm", "attn_q_norm", "attn_k_norm"):
        floats(f"blk.0.{name}.weight", (dim,), [1.] * dim)
    # Qwen35 interleaves each query with its output gate.
    floats("blk.0.attn_q.weight", (dim, 2 * dim),
           (float(i == j) for j in range(2 * dim) for i in range(dim)))
    for name in ("attn_k", "attn_v", "attn_output"):
        floats(f"blk.0.{name}.weight", (dim, dim), (float(i == j) for j in range(dim) for i in range(dim)))
    floats("blk.0.ffn_gate_inp.weight", (dim, 1), [0.] * dim)
    floats("blk.0.ffn_gate_inp_shexp.weight", (dim,), [0.] * dim)
    for name, cols, rows in (("gate", dim, 32), ("up", dim, 32), ("down", 32, dim)):
        weights.append((f"blk.0.ffn_{name}_exps.weight", (cols, rows, 1), 8, bytes(cols * rows // 32 * 34)))
        floats(f"blk.0.ffn_{name}_shexp.weight", (cols, rows), [0.] * (cols * rows))
    # The second layer's KV depends on the first layer's prefill output.
    # With one layer, skipping prefill attention could leave generation unchanged.
    weights.extend([(name.replace("blk.0.", "blk.1."), shape, dtype, payload)
                    for name, shape, dtype, payload in weights if name.startswith("blk.0.")])
    write_model(path, "qwen35moe", dim, 2, {
        "attention.head_count_kv": 1, "attention.key_length": dim, "attention.value_length": dim,
        "rope.dimension_sections": [1, 1, 1],
        "ssm.state_size": 32, "ssm.group_count": 1, "ssm.time_step_rank": 1,
        "ssm.inner_size": 32, "ssm.conv_kernel": 4,
    }, weights)


def qwen4_model(path, ratio, head=256, mixed_state=False, top_k=16):
    dim, rank, idx_dim = 256, 16, 32
    heads, kv = (4, 2) if mixed_state else (1, 1)
    layers = 3 if mixed_state else 2
    weights = []

    def fill(name, shape, value=0.):
        weights.append((name, shape, 0, struct.pack("<f", value) * math.prod(shape)))

    def diag(name, rows, cols):
        payload = bytearray(rows * cols * 4)
        for i in range(min(rows, cols)):
            struct.pack_into("<f", payload, i * (cols + 1) * 4, 1.)
        weights.append((name, (cols, rows), 0, payload))

    def project(name, rows, cols, salt, gain=1.):
        if not mixed_state:
            diag(name, rows, cols)
            return
        payload = bytearray(rows * cols * 4)
        for r in range(rows):
            c = (r + salt) % cols
            struct.pack_into("<f", payload, (r * cols + c) * 4, gain)
            struct.pack_into("<f", payload, (r * cols + (c + 3) % cols) * 4, -.31 * gain)
        weights.append((name, (cols, rows), 0, payload))

    if mixed_state:
        weights.append(("token_embd.weight", (dim, 8), 0,
                        struct.pack(f"<{dim * 8}f", *(math.sin(i * .123) + .4 * math.cos(i * .617)
                                                      for i in range(dim * 8)))))
        # Two-token history and one convolution tap in the middle GDN layer.
        fill("per_layer_token_embd.weight", (dim, 8), .025)
    else:
        diag("token_embd.weight", 8, dim)
    fill("output_hc_norm.weight", (dim,), 1.)
    fill("output_hc_down.weight", (dim, rank))
    fill("output_hc_up.weight", (rank, dim))
    for layer in range(layers):
        prefix = f"blk.{layer}."
        for branch in ("hc_attn", "hc_ffn"):
            fill(prefix + branch + "_norm.weight", (dim,), 1.)
            fill(prefix + branch + "_down.weight", (dim, rank))
            fill(prefix + branch + "_up.weight", (rank, dim))
            fill(prefix + branch + "_inject.weight", (dim, 1))
        if mixed_state and layer == 1:
            for name, rows, salt, gain in (("attn_qkv", 384, 5, .25), ("attn_gate", 128, 9, .3),
                                          ("ssm_beta", 1, 3, .04), ("ssm_alpha", 1, 23, .04)):
                project(prefix + name + ".weight", rows, dim, salt, gain)
            project(prefix + "ssm_out.weight", dim, 128, 2, .08)
            fill(prefix + "ssm_conv1d.weight", (4, 384), .25)
            fill(prefix + "ssm_dt.bias", (1,), -.2)
            fill(prefix + "ssm_a", (1,), -.9)
            fill(prefix + "ssm_norm.weight", (128,), 1.)
            project(prefix + "ple_key.weight", dim, dim, 5, .6)
            project(prefix + "ple_value.weight", dim, dim, 13, .2)
            for name in ("key", "query", "conv"):
                fill(prefix + f"ple_norm_{name}.weight", (dim,), 1.)
            fill(prefix + "ple_conv1d.weight", (2, dim), .08)
        else:
            project(prefix + "attn_q.weight", heads * 2 * head, dim, 3 + layer)
            project(prefix + "attn_k.weight", kv * head, dim, 13 + layer)
            project(prefix + "attn_v.weight", kv * head, dim, 5 + layer, .4)
            project(prefix + "attn_output.weight", dim, heads * head, 23 + layer, .45)
            for name in ("attn_q_norm", "attn_k_norm"):
                fill(prefix + name + ".weight", (head,), 1.)
            if layer == layers - 1 and ratio:
                for name in ("q", "k"):
                    project(prefix + f"indexer.{name}_proj.weight", idx_dim, dim, 5)
                    fill(prefix + f"indexer.{name}_norm.weight", (idx_dim,), 1.)
        fill(prefix + "ffn_gate_inp.weight", (dim, 1))
        fill(prefix + "ffn_gate_inp_shexp.weight", (dim,))
        for name, cols, rows in (("gate", dim, 32), ("up", dim, 32), ("down", 32, dim)):
            weights.append((prefix + f"ffn_{name}_exps.weight", (cols, rows, 1), 8, bytes(cols * rows // 32 * 34)))
            fill(prefix + f"ffn_{name}_shexp.weight", (cols, rows))
    ple = {"ple.layers": [1], "ple.ngram_size": 2, "ple.heads_per_ngram": 1, "ple.conv_kernel": 2,
           "embedding_length_per_layer_input": dim, "ple.eos_token_id": 0,
           "ple.layer_multipliers": [31, 7], "ple.head_offsets": [0], "ple.head_vocab_sizes": [8]}
    write_model(path, "qwen4exp", dim, layers, {
        "hyper_connection.count": 1, "hyper_connection.low_rank": rank,
        "attention.head_count": heads, "attention.head_count_kv": kv,
        "attention.key_length": head, "attention.value_length": head,
        "ssm.state_size": 128, "ssm.group_count": 1, "ssm.time_step_rank": 1,
        "ssm.inner_size": 128, "ssm.conv_kernel": 4,
        "context_length": 96, "rope.dimension_count": 24, "rope.dimension_sections": [4, 4, 4],
        "attention.recurrent_layers": [0, 1, 0] if mixed_state else [0, 0],
        "attention.compress_ratios": [0] * (layers - 1) + [ratio],
        "attention.indexer.head_count": 1, "attention.indexer.key_length": idx_dim, "attention.indexer.top_k": top_k,
        **(ple if mixed_state else {}),
    }, weights)


PROMPT = ",".join(str(i % 8) for i in range(40))


def run(exe, model, selected="turboquant-kv", layout="turbo3v", kv="q8_0", extra=(),
        context=64, batch=64, commands=None, prompt=PROMPT, **switches):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HERD_", "STRATA_"))}
    env.update(HERD_MODULES=selected, HERD_TQ_KV=layout, HERD_SEAM_TRACE="1", **switches)
    entry = ["--serve"] if commands is not None else ["--tokens", prompt, "--max-new", "3"]
    return subprocess.run([exe, "--model", model, *entry, "--max-context", str(context), "--prompt-batch", str(batch),
                           "--kv", kv, "--window", "1", "--no-draft", "--lookup", "0", "--no-graphs",
                           "--threads", "2", "--top-probs", "8", *extra],
                          env=env, input=commands, capture_output=True, text=True, timeout=7)


def refusal(result, message):
    assert result.returncode > 0 and message in result.stderr, result
    assert not result.stdout, result


def probabilities(result):
    return [line for line in result.stderr.splitlines() if line.startswith("top ")]


def check_generation(result, native):
    assert result.returncode == 0 and result.stdout == native, result
    scores = [dict((int(token), float(prob)) for token, prob in
                   (pair.split(":") for pair in line.split()[1:]))
              for line in probabilities(result)]
    assert len(scores) == 3 and all(len(row) == 8 and
        all(math.isfinite(p) and 0 <= p <= 1 for p in row.values()) for row in scores), result
    return scores


def native_matches(exe, model, **kwargs):
    base = run(exe, model, selected="none", **kwargs)
    off = run(exe, model, layout="none", **kwargs)
    assert base.returncode == off.returncode == 0, (base, off)
    # Native kernels can round tied logits in a different order between runs.
    # Compare every vocabulary entry by token id, not its printed rank.
    base_scores = check_generation(base, off.stdout)
    off_scores = check_generation(off, base.stdout)
    for a, b in zip(base_scores, off_scores):
        assert a.keys() == b.keys() and all(math.isclose(a[t], b[t], rel_tol=1e-5) for t in a), (a, b)
    assert "compressed write+" not in off.stderr, off
    return off.stdout


LAYOUTS = ("turbo3v", "turbo4k3v", "saw4k4v")


def qwen4_paths(exe, diagnostic, model, tmp):
    native_matches(exe, model)
    leap_ok = run(exe, model, selected="leapquant-v3", layout="none", HERD_LEAP="1")
    assert leap_ok.returncode == 0 and "Qwen4 sigmoid GDN compact state" in leap_ok.stderr, leap_ok
    files = {layout: tmp / f"qwen4-{layout}.state" for layout in ("none", *LAYOUTS)}
    for layout, file in files.items():
        trace = f"Qwen4 {layout} compressed write+"
        result = run(exe, model, layout=layout, commands=f"GEN 3 {PROMPT}\nSAVE {file}\nQUIT\n")
        assert result.returncode == 0 and "\nSAVED " in result.stdout, result
        if layout == "none":
            assert "compressed write+" not in result.stderr, result
            continue
        assert f"{trace}prefill layer=0 rows=39\n" in result.stderr, result
        assert f"{trace}decode layer=0 rows=1\n" in result.stderr, result
        assert f"{trace}qsa layer=1 rows=39\n" in result.stderr, result
        assert file.stat().st_size < files["none"].stat().st_size
        restored = run(exe, model, layout=layout, commands=f"RESTORE {file}\nQUIT\n")
        assert restored.returncode == 0 and "\nRESTORED " in restored.stdout, restored
        bad = run(exe, model, layout=layout, commands=f"RESTORE {files['none']}\nQUIT\n")
        assert bad.returncode == 0 and "SERR invalid " in bad.stdout and "RESTORED " not in bad.stdout, bad
    for order, layout in enumerate(LAYOUTS):
        file = files[LAYOUTS[order - 1]]
        bad = run(exe, model, layout=layout, commands=f"RESTORE {file}\nQUIT\n")
        assert bad.returncode == 0 and "SERR invalid " in bad.stdout and "RESTORED " not in bad.stdout, bad
    for kv in ("fp16", "q4_0"):
        opts = {"kv": kv, "extra": ("--batch", "2", "--check-batch", "2", "--check-stagger")}
        base = run(exe, model, selected="none", **opts)
        fallback = run(exe, model, **opts)
        assert base.returncode == fallback.returncode == 0 and base.stdout == fallback.stdout, (base, fallback)
        assert "Qwen4 native KV" in fallback.stderr and "compressed write+" not in fallback.stderr, fallback
    for kv, extra in (("fp16", ("--basinkv", "--basinkv-resident", "256")),
                      ("q8_0", ("--kv-resident", "32"))):
        base = run(exe, model, selected="none", kv=kv, extra=extra)
        fallback = run(exe, model, kv=kv, extra=extra)
        assert base.returncode == fallback.returncode == 0 and base.stdout == fallback.stdout, (base, fallback)
        assert "Qwen4 native KV" in fallback.stderr and "compressed write+" not in fallback.stderr, fallback
    refusal(run(exe, model, HERD_HACHI="1", kv="fp16"), "Qwen4 (qwen4exp) BFLA/Hachi require resident compressed KV")
    invalid = tmp / "qwen4-h128.gguf"
    qwen4_model(invalid, 4, head=128)
    refusal(run(exe, invalid), "Qwen4 (qwen4exp) compressed KV requires 256-wide heads")
    print("Qwen4: Leap and three compressed layouts allowed in service; QSA/archives and native FP16/Q4/BasinKV/stream")


def qwen4_providers(exe, diagnostic):
    with tempfile.TemporaryDirectory(dir=".") as tmp:
        model = Path(tmp) / "qwen4-provider.gguf"
        qwen4_model(model, 4, mixed_state=True)
        switches = dict(HERD_BFLA="1", HERD_BFLA_MIN_KEYS="256", HERD_BFLA_RATIO="0.25",
                        HERD_BFLA_SINK="0", HERD_BFLA_RECENT="1", HERD_BFLA_TAIL="0",
                        HERD_HACHI="1", HERD_HACHI_MIN_KEYS="512", HERD_HACHI_SINK="16",
                        HERD_HACHI_RECENT="32")
        prompt = ",".join(str((i * 13 + i // 7) % 8) for i in range(768))
        opts = dict(prompt=prompt, context=4096, batch=768, layout="saw4k4v", **switches)
        refusal(run(exe, model, **dict(opts, kv="fp16")),
                "Qwen4 (qwen4exp) BFLA/Hachi require resident compressed KV")
        result = run(exe, model, **opts)
        assert result.returncode == 0, result
        check_generation(result, result.stdout)
        for provider in ("BFLA", "HachiWare"):
            trace = f"{provider} CUDA V2 Qwen4 attention visit="
            hits = [line.partition(trace)[2] for line in result.stderr.splitlines() if trace in line]
            assert hits and set(hits) == {"0 layer=0"}, result
        assert "compressed write+qsa layer=2" in result.stderr, result
        denied = subprocess.run([exe, "--model", model, "--tokens", "1,2", "--no-graphs"],
            env=dict(os.environ, HERD_MODULES="turboquant-kv", HERD_TQ_KV="saw4k4v",
                     HERD_QWEN4_HACHI_VMM="1"), capture_output=True, text=True, timeout=4)
        assert denied.returncode != 0 and "HERD_QWEN4_HACHI_VMM=1 requires a diagnostic executable" in denied.stderr, denied
        refusal(run(diagnostic, model, **dict(opts, HERD_QWEN4_HACHI_VMM="1")),
                "Qwen4 Hachi VMM cannot reclaim a complete page before the dense attention boundary")

        # A real Qwen4 asset may put its indexer on every full-attention
        # layer. Below the QSA threshold those layers still run dense.
        qwen4_model(model, 4, mixed_state=True, top_k=1024)
        result = run(exe, model, **opts)
        check_generation(result, result.stdout)
        for provider in ("BFLA", "HachiWare"):
            assert f"{provider} CUDA V2 Qwen4 attention visit=2 layer=2" in result.stderr, result


def yarn_archives(exe, model, tmp):
    scaled = tmp / "qwen4-yarn.state"
    native = tmp / "qwen4-native-rope.state"
    for file, factor in ((native, "off"), (scaled, "2")):
        saved = run(exe, model, selected="yarn-rope", commands=f"GEN 3 {PROMPT}\nSAVE {file}\nQUIT\n",
                    HERD_YARN_FACTOR=factor)
        assert saved.returncode == 0 and "\nSAVED " in saved.stdout, saved
    for file, factor, matches in ((scaled, "2", True), (scaled, "4", False),
                                   (scaled, "off", False), (native, "2", False)):
        restored = run(exe, model, selected="yarn-rope", commands=f"RESTORE {file}\nQUIT\n",
                       HERD_YARN_FACTOR=factor)
        assert restored.returncode == 0 and ("\nRESTORED " in restored.stdout) == matches, restored
        if not matches:
            assert "SERR invalid " in restored.stdout, restored


def main(exe, diagnostic):
    # SAVE requires 4 GiB free on the destination filesystem. Use CTest's
    # build filesystem rather than the shared and often small /tmp tmpfs.
    with tempfile.TemporaryDirectory(dir=".") as tmp:
        qwen = Path(tmp) / "qwen4-qsa.gguf"
        qwen4_model(qwen, 4)
        sage = Path(tmp) / "qwen35.gguf"
        sage_model(sage)
        if len(sys.argv) > 3 and sys.argv[3] == "--yarn":
            qwen_yarn = run(exe, qwen, selected="yarn-rope", HERD_YARN_FACTOR="2")
            assert qwen_yarn.returncode == 0 and "yarn-rope:" in qwen_yarn.stderr, qwen_yarn
            sage_yarn = run(exe, sage, selected="yarn-rope", HERD_YARN_FACTOR="2", HERD_YARN_ORIG_CTX="64")
            assert sage_yarn.returncode == 0 and "yarn-rope:" in sage_yarn.stderr, sage_yarn
            yarn_archives(exe, qwen, Path(tmp))
            inkling = Path(tmp) / "inkling-position-type.gguf"
            write_model(inkling, "inkling2_loop", 256, 1, {"rope.dimension_count": 0})
            refusal(run(exe, inkling, selected="yarn-rope", HERD_YARN_FACTOR="2"),
                    "Inkling2 target uses learned relative position bias, not RoPE")
            print("YaRN: allowed in service for Qwen4/Sage; archives and Inkling rejection")
            return
        qwen4_paths(exe, diagnostic, qwen, Path(tmp))
        denied = run(exe, sage, layout="saw4k4v", HERD_HACHI="1", HERD_SAGE_HACHI_VMM="1")
        assert denied.returncode != 0 and not denied.stdout and (
            "HERD_SAGE_HACHI_VMM=1 requires a diagnostic executable and compressed HERD_TQ_KV"
            in denied.stderr), denied
        denied_diag = run(diagnostic, sage, layout="saw4k4v", HERD_HACHI="1", HERD_SAGE_HACHI_VMM="1")
        assert denied_diag.returncode != 0 and not denied_diag.stdout and (
            "Qwen35 Hachi VMM requires two KV heads" in denied_diag.stderr), denied_diag
        for layout in LAYOUTS:
            res = run(exe, sage, layout=layout)
            assert res.returncode == 0 and f"Qwen35 {layout} compressed write+" in res.stderr, res
        leap_sage = run(exe, sage, selected="leapquant-v3", layout="none", HERD_LEAP="1")
        assert leap_sage.returncode == 0 and "compact=" in leap_sage.stderr, leap_sage
        combo = run(exe, sage, selected="turboquant-kv,leapquant-v3", layout="saw4k4v",
                    extra=("--batch", "2"), commands="QUIT\n", HERD_LEAP="1")
        assert combo.returncode == 0 and "\nREADY " in combo.stdout, combo
        for switches in ({"HERD_BFLA": "1"}, {"HERD_HACHI": "1"}, {"HERD_BFLA": "1", "HERD_HACHI": "1"}):
            res = run(exe, sage, layout="saw4k4v", **switches)
            assert res.returncode == 0 and "Qwen35 saw4k4v compressed write+" in res.stderr, res
        refusal(run(exe, sage, kv="fp16"), "turboquant-kv: Qwen35 requires --kv q8_0")
        ids = PROMPT.split(",")
        # Generation evaluates the last prompt token separately. 32/33 input
        # tokens put the first attention call just below/at the 32-row gate.
        below_rows = ",".join(ids[:32])
        at_rows = ",".join(ids[:33])
        native_below = native_matches(exe, sage, prompt=below_rows)
        native_at = native_matches(exe, sage, prompt=at_rows)

        # With one head and a 256-row chunk, 32768 fits only the 8Mi-float
        # reserve; 32769 also fits the score tile. Same prompt and codec.
        for layout in ("turbo3v", "turbo4k3v", "saw4k4v"):
            trace = f"Qwen35 {layout} compressed write+"
            answers = []
            for prompt, native, context, path, rows in (
                (below_rows, native_below, 32769, "decode", 31),
                (at_rows, native_at, 32768, "decode", 32),
                (at_rows, native_at, 32769, "prefill", 32),
            ):
                result = run(diagnostic, sage, layout=layout, prompt=prompt, context=context, batch=256)
                answers.append(check_generation(result, native))
                assert f"{trace}{path} rows={rows}\n" in result.stderr, result
                assert f"{trace}decode rows=1\n" in result.stderr, result
                if path == "decode":
                    assert f"{trace}prefill" not in result.stderr, result

            split_scores, gemm_scores = answers[-2:]
            for split, gemm in zip(split_scores, gemm_scores):
                assert split.keys() == gemm.keys() and all(
                    math.isclose(split[t], gemm[t], rel_tol=1e-4) for t in split), (layout, split, gemm)
            max_diff = max(abs(split[t] - gemm[t]) for split, gemm in zip(split_scores, gemm_scores) for t in split)

            # Check two sequences with different prompt lengths and last tokens;
            # assert combined dispatch as well as equality to separate runs.
            result = run(diagnostic, sage, layout=layout, prompt=at_rows,
                         extra=("--batch", "2", "--check-batch", "2", "--check-stagger"))
            assert result.returncode == 0 and f"{trace}rows-decode rows=2\n" in result.stderr, result
            print(f"Qwen35 {layout}: split-K 31/32 rows, GEMM 32 rows, decode 1 row, batch 2 rows; "
                  f"split-K vs GEMM max probability difference {max_diff:.6g}")
        # Compressed bytes, not a label, must cross the session boundary.
        compressed = Path(tmp) / "compressed.state"
        native_state = Path(tmp) / "native.state"
        for path, layout in ((compressed, "turbo3v"), (native_state, "none")):
            result = run(diagnostic, sage, layout=layout, commands=f"GEN 3 {PROMPT}\nSAVE {path}\nQUIT\n")
            assert result.returncode == 0 and "\nSAVED " in result.stdout, result
        assert compressed.stat().st_size < native_state.stat().st_size
        result = run(diagnostic, sage, commands=f"RESTORE {compressed}\nQUIT\n")
        assert result.returncode == 0 and "\nRESTORED " in result.stdout, result
        result = run(diagnostic, sage, commands=f"RESTORE {native_state}\nQUIT\n")
        assert result.returncode == 0 and "SERR invalid " in result.stdout and "RESTORED " not in result.stdout, result
    print("CUDA TurboQuant model paths: PASS")


if __name__ == "__main__":
    if hasattr(resource, "RLIMIT_CORE"):
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if len(sys.argv) > 3 and sys.argv[3] == "--qwen4-providers":
        qwen4_providers(sys.argv[1], sys.argv[2])
    else:
        main(sys.argv[1], sys.argv[2])
