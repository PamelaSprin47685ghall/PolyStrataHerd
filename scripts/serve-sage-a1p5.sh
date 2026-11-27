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
# Turbo3 V degenerates into a perfect period-55 loop on 512-token greedy
# output (teacher-forced logits: mean KL 0.0059, top-1 8/9; Q8 V is bit-identical
# to none).  Quality first, so the zero-patch baseline is the default.  Set
# HERD_MODULES=turboquant-kv explicitly to save ~0.85 GiB of KV at 262144 and
# accept the degeneration.
export HERD_MODULES="${HERD_MODULES:-none}"
export PYTHONPATH="$ROOT/third_party/upstream/terminal${PYTHONPATH:+:$PYTHONPATH}"

exec python3 "$ROOT/third_party/upstream/terminal/serve/server.py" \
  --engine strata \
  --config "$CONFIG" \
  --host "$HOST" \
  --port "$PORT"
