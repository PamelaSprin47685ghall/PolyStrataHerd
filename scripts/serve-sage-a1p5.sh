#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="${SAGE_CONFIG:-$ROOT/runtime/sage-a1p5/strata-sage-a1p5.json}"
HOST="${SAGE_HOST:-127.0.0.1}"
PORT="${SAGE_PORT:-8080}"
ROCM_ROOT="${ROCM_PATH:-/opt/rocm/core-10.2}"

export ROCM_PATH="$ROCM_ROOT"
export LD_LIBRARY_PATH="$ROCM_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}"
export HERD_SEAM_TRACE="${HERD_SEAM_TRACE:-1}"
# turboquant-kv is the default.  Layout: 3-bit V plus upstream-form K, with the
# upstream-shape prefill GEMM, the decode fast path (D6/D7) and the D12 fused
# key-chunked online-softmax decode kernel behind 11 seams.  Measured
# (build-turbo b7dcae63): 65k decode 1.24-1.38x (46.98 / 50.27 vs 37.77 / 36.31
# tok/s), 65k prefill 1.22x (804 vs 657 tok/s), 512-token single stream 1.027x
# (78.2 vs 76.3 on the English F# prompt), real --batch 2 decode 0.964-1.001
# (the spread follows expert slots).  3-bit V is NOT bit-exact: output may
# diverge from none at token 1 (KL/top1 acceptance still passes, statistics do
# not degenerate) - use HERD_MODULES=none where bitwise reproducibility matters.
# Absolute throughput is 78-79.5 tok/s across registers; none only leads on
# high-repetition short text where its copy drafter guesses up to 64.8% right.
# Not measured yet: the full 262136-token load on this build.
# Set HERD_MODULES=none for the byte-identical zero-patch baseline.
# A/B acceptance lives in tools/bench_modules.py (single stream, true --batch 2,
# dflash2, and both together); this script only serves one fixed configuration.
# `none` is the zero-patch baseline every module must beat.
# Default modules: those compiled into this build.  The selector refuses an unknown
# name, so the default is derived from the image instead of assuming every module was
# configured; a module that is not in the binary is simply not requested.  An explicit
# HERD_MODULES (including `none`) always wins, and requesting a module the binary does
# not carry still fails loudly in the selector, as it should.
if [ -z "${HERD_MODULES+set}" ]; then
  HERD_MODULES="turboquant-kv,yarn-rope"
  _sage_exe="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["exe"])' "$CONFIG" 2>/dev/null || true)"
  if [ -n "$_sage_exe" ] && [ -f "$_sage_exe" ]; then
    for _sage_mod in stable-checkpoint resident-trim; do
      if grep -qa -- "$_sage_mod" "$_sage_exe" 2>/dev/null; then
        HERD_MODULES="$HERD_MODULES,$_sage_mod"
      fi
    done
  fi
  export HERD_MODULES
fi
# The cache layout is named explicitly: an unset HERD_TQ_KV now installs no seam at
# all, so this default is what keeps the served engine on a measured layout instead of
# silently running the unpatched one.  turbo4k3v is 4-bit keys + 3-bit values, 464 B a
# row (vs 744 for turbo3v and 1088 for native q8_0), and passed the teacher-forced gate
# (mean KL 0.00302 / max 0.01017 / top-1 9/9).  It costs 2.2% single-stream decode and
# 3.1% at --batch 2; its ~700 MiB VRAM win at 262144 is still unmeasured, so a service
# that must maximise short-context throughput can opt back with HERD_TQ_KV=turbo3v.
export HERD_TQ_KV="${HERD_TQ_KV:-turbo4k3v}"
# YaRN beyond the trained 262144 window, per the published Qwen3.6-35B-A3B recipe (vLLM's
# Qwen3.6-35B-A3B.yaml names factor 2.0 for ~524K; the checkpoint itself ships rope_type
# "default" and no rope.scaling keys, so the scaling is a run-time choice).  freq_base 1e7 and
# n_rot 64 are the GGUF's own rope.freq_base and rope.dimension_count (0.25 * head_dim 256);
# orig_ctx 262144 is the GGUF context_length.  With ext_factor 1 and the default attention
# factor the module derives freq_scale 0.5, corr [14, 22] and mscale 1.069315.
# Set HERD_YARN_FACTOR=none (or off/0) for the trained-context behaviour: unset installs no
# seam at all, so an unscaled run is byte-identical to one without this module.
export HERD_YARN_FACTOR="${HERD_YARN_FACTOR:-2.0}"
export HERD_YARN_ORIG_CTX="${HERD_YARN_ORIG_CTX:-262144}"
export PYTHONPATH="$ROOT/third_party/upstream/terminal${PYTHONPATH:+:$PYTHONPATH}"

exec python3 "$ROOT/third_party/upstream/terminal/serve/server.py" \
  --engine strata \
  --config "$CONFIG" \
  --host "$HOST" \
  --port "$PORT"
