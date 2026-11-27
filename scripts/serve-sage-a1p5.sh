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
# turboquant-kv is the default.  Current layout: 3-bit V (50 B / 128 values plus
# a per-row alpha_ls scale) with the upstream-form K (512 B codes + 32 B scales),
# and the upstream-shape prefill GEMM, decode fast path and 64-split long-context
# path behind 11 seams.  Teacher-forced mean KL 0.00320 with top-1 10/10; the
# old 512-token period-55 degeneration is gone.  Cost: 7221-token prefill
# 0.947x, 512-token single-stream decode 0.96-0.97x, real --batch 2 decode
# 0.9883x (steady 0.9885x).  At 65k the prefill is 1.225x faster (805 vs 657
# tok/s) while decode is 0.9328x (34.28 vs 36.75 tok/s), the one metric still
# below the 0.95 gate; expert slots come out 8 higher (10187 vs 10179).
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
