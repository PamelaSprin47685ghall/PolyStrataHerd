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
# Turbo3 V is 4-bit now (66 B/128 dim, 16-level Lloyd-Max): teacher-forced
# top-1 9/9 and the 512-token period-55 degeneration is gone (best-period match
# 0.060 vs 1.000 for the 3-bit layout).  It still costs 2.49x prefill time and
# ~0.81x dual-stream decode, so the zero-patch baseline stays the default.  Set
# HERD_MODULES=turboquant-kv to trade those for ~1.0 GiB less KV at 262144.
# Net value at max_context 262144 (2026-11-27): the 3-bit V saving (860 MiB)
# is offset by the 512 MiB score_ budget and the KV pool is allocated lazily, so
# experts drop 10179 -> 9798 while prefill costs 1.52x and full 262k does not
# finish.  Keep the zero-patch baseline; enable turboquant-kv only when memory,
# not latency, is the binding constraint.
export HERD_MODULES="${HERD_MODULES:-none}"
export PYTHONPATH="$ROOT/third_party/upstream/terminal${PYTHONPATH:+:$PYTHONPATH}"

exec python3 "$ROOT/third_party/upstream/terminal/serve/server.py" \
  --engine strata \
  --config "$CONFIG" \
  --host "$HOST" \
  --port "$PORT"
