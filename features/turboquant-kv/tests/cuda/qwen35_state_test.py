"""Synthetic CUDA Qwen35 GDN ownership regression (no external GGUF)."""

import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cuda_model_paths import write_model


def fixture(path, clover):
    dim, head, conv = 256, 128, 512
    weights = []

    def floats(name, shape, values):
        n = math.prod(shape)
        payload = struct.pack("<f", values) * n if isinstance(values, float) else struct.pack(f"<{n}f", *values)
        weights.append((name, shape, 0, payload))

    def map_rows(name, cols, rows, shift, scale):
        # Distinct sparse projections give each GDN layer/head a different
        # state, with nonzero convolution history and dense KV values.
        floats(name, (cols, rows), (scale * (1 if c == (r + shift) % cols else
            -.4 if c == (3 * r + 5 + shift) % cols else .005 * (r % 9 - 4))
            for r in range(rows) for c in range(cols)))

    map_rows("token_embd.weight", dim, 8, 0, 1.)
    floats("output_norm.weight", (dim,), 1.)
    recurrent = (True, False, True, False, True, True)
    for layer, gdn in enumerate(recurrent + (() if clover else (False,))):
        p = f"blk.{layer}."
        floats(p + "attn_norm.weight", (dim,), 1.)
        floats(p + "post_attention_norm.weight", (dim,), 1.)
        if gdn:
            map_rows(p + "attn_qkv.weight", dim, conv, 7 * layer, .8)
            map_rows(p + "attn_gate.weight", dim, dim, 3 * layer, .6)
            floats(p + "ssm_conv1d.weight", (4, conv), (.06, -.1, .2, .8) * conv)
            floats(p + "ssm_dt.bias", (2,), -.2)
            floats(p + "ssm_a", (2,), -.9)
            map_rows(p + "ssm_alpha.weight", dim, 2, 0, .04)
            map_rows(p + "ssm_beta.weight", dim, 2, 2, .16)
            floats(p + "ssm_norm.weight", (head,), 1.)
            map_rows(p + "ssm_out.weight", dim, dim, 2 * layer, .48)
            if clover:
                floats(p + "ssm_conv1d.weight_right", (3, conv), .08)
                floats(p + "ssm_bd_logit_scale.weight", (2,), .08)
                floats(p + "ssm_bd_history.bias", (2,), .02)
                floats(p + "ssm_bd_history.weight", (2,), .03)
        else:
            map_rows(p + "attn_q.weight", dim, 2 * dim, layer, .5)
            map_rows(p + "attn_k.weight", dim, dim, layer, .4)
            map_rows(p + "attn_v.weight", dim, dim, layer + 3, .4)
            map_rows(p + "attn_output.weight", dim, dim, 2 * layer, .06)
            floats(p + "attn_q_norm.weight", (dim,), 1.)
            floats(p + "attn_k_norm.weight", (dim,), 1.)
        floats(p + "ffn_gate_inp.weight", (dim, 1), 0.)
        floats(p + "ffn_gate_inp_shexp.weight", (dim,), 0.)
        for name, cols, rows in (("gate", dim, 32), ("up", dim, 32), ("down", 32, dim)):
            weights.append((p + f"ffn_{name}_exps.weight", (cols, rows, 1), 8, bytes(cols * rows // 32 * 34)))
            floats(p + f"ffn_{name}_shexp.weight", (cols, rows), 0.)
    if not clover:
        p = f"blk.{len(recurrent)}.nextn."
        map_rows(p + "eh_proj.weight", 2 * dim, dim, 0, .4)
        floats(p + "enorm.weight", (dim,), 1.)
        floats(p + "hnorm.weight", (dim,), 1.)
    geometry = {
        "attention.head_count_kv": 1, "attention.key_length": dim, "attention.value_length": dim,
        "context_length": 64, "rope.dimension_sections": [1, 1, 1],
        "ssm.state_size": head, "ssm.group_count": 1,
        "ssm.time_step_rank": 2, "ssm.inner_size": dim, "ssm.conv_kernel": 4,
    }
    if not clover:
        geometry["nextn_predict_layers"] = 1
    write_model(path, "clover_moe" if clover else "qwen35moe", dim, len(recurrent) + (not clover),
                geometry, weights, {"tokenizer.ggml.mask_token_id": 1} if clover else None)


def run(exe, model, mode, modules, leap, graph, kv="turbo3v", **switches):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HERD_", "STRATA_"))}
    env.update(HERD_MODULES=modules, HERD_LEAP=str(int(leap)), HERD_TQ_KV=kv,
               HERD_SEAM_TRACE="1", STRATA_BLOCK_GUESS="1", **switches)
    args = [exe, str(model), mode, "leap" if leap and "leapquant-v3" in modules else "native",
            "graph" if graph else "eager"]
    result = subprocess.run(args, env=env, capture_output=True, text=True, timeout=7)
    assert result.returncode == 0 and "state ownership PASS" in result.stdout, (args, modules, result)
    return [float(v) for line in result.stdout.splitlines() if line.startswith("logits ") for v in line.split()[1:]]


def error(a, b):
    assert len(a) == len(b) == 72, (a, b)
    return max(abs(x - y) for x, y in zip(a, b))


def main(exe):
    both = "turboquant-kv,leapquant-v3"
    with tempfile.TemporaryDirectory() as work:
        mtp = Path(work) / "mtp.gguf"
        clover = Path(work) / "clover.gguf"
        fixture(mtp, False)
        fixture(clover, True)
        eager = {}
        for modules in ("none", "turboquant-kv", "leapquant-v3", both):
            leap = "leapquant-v3" in modules
            eager[modules] = run(exe, mtp, "mtp", modules, leap, False)
            recorded = run(exe, mtp, "mtp", modules, leap, True)
            assert error(recorded, eager[modules]) < 0.0002, (modules, error(recorded, eager[modules]))
        for modules in ("turboquant-kv", "leapquant-v3", both):
            diff = error(eager[modules], eager["none"])
            assert 0 < diff < .07, (modules, diff)
            print(f"{modules}: maximum absolute logit difference vs none {diff:.7g}")
        # Both module orders and both runtime disable switches go through the
        # exact same inference, allocation and rollback checks.
        assert eager[both] == run(exe, mtp, "mtp", "leapquant-v3,turboquant-kv", True, False)
        assert eager["turboquant-kv"] == run(exe, mtp, "mtp", both, False, False)
        assert eager["leapquant-v3"] == run(exe, mtp, "mtp", both, True, False, "none")
        assert eager["none"] == run(exe, mtp, "mtp", both, False, False, "none")
        if len(sys.argv) > 2:
            y = {"HERD_YARN_FACTOR": "4", "HERD_YARN_EXT_FACTOR": "0"}
            assert error(run(exe, mtp, "mtp", "yarn-rope", False, False, "none"), eager["none"]) < 1e-6
            stack = both + ",yarn-rope"
            scaled = run(exe, mtp, "mtp", stack, True, False, **y)
            assert error(scaled, eager[both]) > 1e-5
            assert error(run(exe, mtp, "mtp", stack, True, True, **y), scaled) < 0.0002
        run(exe, mtp, "partial", both, True, False)
        for modules in ("none", "leapquant-v3", both):
            run(exe, clover, "clover", modules, modules != "none", True)
    print("CUDA Qwen35 recurrent state ownership: PASS")


if __name__ == "__main__":
    main(sys.argv[1])
