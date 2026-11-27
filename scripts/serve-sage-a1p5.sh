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
export HERD_MODULES="${HERD_MODULES:-turboquant-kv}"
export PYTHONPATH="$ROOT/third_party/upstream/terminal${PYTHONPATH:+:$PYTHONPATH}"

exec python3 "$ROOT/third_party/upstream/terminal/serve/server.py" \
  --engine strata \
  --config "$CONFIG" \
  --host "$HOST" \
  --port "$PORT"
