#!/usr/bin/env python3
"""One small deterministic engine witness. Requires an idle local gfx1030 and private P1 image."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
SUMMARY = re.compile(
    rb"^\[kv-p1\] code=0 open=(\d+) alloc=(\d+) store_one=(\d+) store_many=(\d+) attn_one=(\d+) attn_many=(\d+)$",
    re.M,
)
SHADOW = re.compile(
    rb"^\[kv-shadow\] phase=(prefill|decode) pos=(\d+) head_rows=(\d+) scales=0 codes=0 decoded=0 failures=0 fp64_scales=(\d+) fp64_codes=(\d+)$",
    re.M,
)
PROMPT = "Explain how a Fenwick tree answers prefix-sum queries. Give a worked example with six elements."
STAGED_SUFFIX = (" Start with six nonzero values, show exactly which internal cells each point update touches, "
                 "and then contrast the traversal for queries at indices five and six. Continue with a brief discussion of range sums.")


def ensure(test, message):
    if not test:
        raise RuntimeError(message)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--shadow", action="store_true", help="Check two real K/V selections")
    parser.add_argument("--attention", action="store_true", help="Compare full causal-prefix attention; implies --shadow")
    parser.add_argument("--staged-prompt", action="store_true", help="Require an actual staged in-engine prefill call")
    parser.add_argument("--rocm", default="/opt/rocm/core-10.2")
    parser.add_argument("--vram-sensor", type=Path, default=Path("/sys/class/drm/card1/device/mem_info_vram_used"))
    args = parser.parse_args()
    if args.staged_prompt and not args.attention:
        parser.error("--staged-prompt requires --attention")
    if args.attention:
        args.shadow = True
    exe = args.exe.resolve(strict=True)
    model = args.model.resolve(strict=True)
    args.out.mkdir(mode=0o700)  # Refuse to overwrite pre-existing evidence.
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HERD_", "STRATA_"))}
    env.update(ROCM_PATH=args.rocm, LD_LIBRARY_PATH=args.rocm + "/lib", HIP_VISIBLE_DEVICES="0")

    def invoke(tag, selection, flags):
        child_env = {**env, "HERD_MODULES": selection}
        if args.shadow and tag == "trace":
            child_env["HERD_KV_P1_SHADOW"] = "1"
            if args.attention:
                child_env["HERD_KV_P1_ATTENTION"] = "1"
        receipt = subprocess.run([exe, *flags], env=child_env,
                                 stdin=subprocess.DEVNULL, capture_output=True, timeout=240, check=False)
        (args.out / (tag + ".out")).write_bytes(receipt.stdout)
        (args.out / (tag + ".err")).write_bytes(receipt.stderr)
        return receipt

    reject = invoke("reject-serve", "kv-p1-trace", ["--serve"])
    ensure(reject.returncode == 2 and b"admission rejected" in reject.stderr, "trace accepted serve")
    reject = invoke("reject-owner", "turboquant-kv,kv-p1-trace", ["--help"])
    # A private, trace-only image can reject the uncompiled name at selection;
    # a relinked multi-module image must reach and fail the sole-owner guard.
    ensure(reject.returncode != 0 and
           (b"no other cache owner allowed" in reject.stderr or b"not compiled in" in reject.stderr)
           and not re.search(rb"seam .* @", reject.stderr), "mixed owners not refused before install")
    reject = invoke("reject-implicit", "all", ["--help"])
    ensure(reject.returncode != 0 and b"no other cache owner allowed" in reject.stderr
           and not re.search(rb"seam .* @", reject.stderr), "trace accepted implicit selection")

    sys.path.insert(0, str(ROOT / "third_party/upstream/terminal"))
    from serve.server import load_tokenizer
    tokens = load_tokenizer(args.tokenizer).encode(PROMPT + (STAGED_SUFFIX if args.staged_prompt else ""),
                                                  parse_special=True)
    flags = ["--model", str(model), "--tokens", ",".join(map(str, tokens)),
             "--max-new", "32", "--max-context", "8192", "--batch", "0", "--no-graphs",
             "--lookup", "0", "--no-draft", "--window", "1", "--kv", "q8_0",
             "--temperature", "0", "--vram-reserve-mib", "512", "--expert-gpu-reserve-mib", "0"]
    probes = []
    for tag, selection in (("off", "none"), ("trace", "kv-p1-trace")):
        usage = int(args.vram_sensor.read_text().strip())
        ensure(0 <= usage < 512 * 1024 * 1024, "GPU is busy; did not start " + tag)
        receipt = invoke(tag, selection, flags)
        ensure(receipt.returncode == 0, tag + " execution failed; inspect saved stderr")
        probes.append(receipt)
    off, trace = probes
    ensure(SUMMARY.search(off.stderr) is None, "disabled trace emitted counters")
    m = SUMMARY.search(trace.stderr)
    ensure(m is not None, "trace emitted no successful counters")
    opened, allocated, ss, sm, ads, adm = map(int, m.groups())
    ensure(opened == 1 and allocated > 0 and min(ss, sm, ads, adm) > 0,
           "missing native allocation/store/read path")
    ensure(ss == ads and sm == adm, "native attention and stores disagree for this fixture")
    ensure(off.stdout == trace.stdout and re.fullmatch(rb"\d+(,\d+){31}\s*", trace.stdout),
           "changed output or did not get all 32 tokens")
    shadow = {}
    if args.shadow:
        snapshots = SHADOW.findall(trace.stderr)
        ensure(len(snapshots) == 2 and [x[0] for x in snapshots] == [b"prefill", b"decode"],
               "expected exactly one shadow snapshot for each real phase")
        (_, prefill, prefill_heads, p_fs, p_fc), (_, decode, decode_heads, d_fs, d_fc) = snapshots
        ensure(int(prefill_heads) == 4 and int(decode_heads) == 2
               and int(prefill) + 2 <= len(tokens) and int(decode) == len(tokens), "shadow row identity or shape was not proven")
        shadow = {"prefill_start": int(prefill), "decode_start": int(decode),
                  "prefill_physical_heads": int(prefill_heads), "decode_physical_heads": int(decode_heads),
                  "fp64_scale_differences": int(p_fs) + int(d_fs),
                  "fp64_code_differences": int(p_fc) + int(d_fc)}
        ensure(SHADOW.search(off.stderr) is None, "disabled image unexpectedly captured rows")
    attention = []
    if args.attention:
        for line in trace.stderr.decode("ascii", errors="replace").splitlines():
            if not line.startswith("[kv-attention] phase="):
                continue
            item = dict(word.split("=", 1) for word in line.split()[1:])
            for name in ("layer", "n", "query_pos", "prefix", "heads", "channels", "scales",
                         "codes", "bad_rows", "bad_heads", "tolerance_failures"):
                item[name] = int(item[name])
            for name in ("codec_max", "codec_rms", "gpu_max", "gpu_rms"):
                item[name] = float(item[name])
                ensure(math.isfinite(item[name]) and item[name] >= 0, "invalid error metric")
            ensure(item["layer"] == 3 and item["heads"] == 16 and item["channels"] == 4096
                   and item["prefix"] == item["query_pos"] + 1 and
                   all(item[k] == 0 for k in ("scales", "codes", "bad_rows", "bad_heads", "tolerance_failures")),
                   "attention witness was not a complete valid comparison")
            attention.append(item)
        ensure(len(attention) == 2 and [x["phase"] for x in attention] == ["prefill", "decode"],
               "expected complete attention evidence at both phases")
        prefill, decode = attention
        ensure(prefill["query_pos"] < len(tokens) and decode["query_pos"] == len(tokens)
               and decode["n"] == 1 and decode["backend"] == "short-attend", "generation boundary was not proven")
        if args.staged_prompt:
            ensure(prefill["n"] >= 32 and prefill["backend"] == "staged-attend-batch", "staged call did not occur")
        else:
            ensure(1 < prefill["n"] < 32 and prefill["backend"] == "short-attend", "short prefill was not proven")
        ensure(b"[kv-attention]" not in off.stderr, "off arm attempted attention shadow")
    with exe.open("rb") as binary:
        binary_hash = hashlib.file_digest(binary, "sha256").hexdigest()
    data = {"binary_sha256": binary_hash,
            "prompt_tokens": len(tokens), "output_tokens_exact": 32,
            "stdout_sha256": hashlib.sha256(trace.stdout).hexdigest(),
            "open": opened, "alloc": allocated, "store_one": ss, "store_many": sm,
            "attention_one": ads, "attention_many": adm, "shadow": shadow, "attention": attention}
    (args.out / "result.json").write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(data))


if __name__ == "__main__":
    run()
