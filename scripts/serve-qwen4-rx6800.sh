#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="${QWEN4_CONFIG:-$ROOT/configs/strata-qwen4-rx6800.json}"
HOST="${QWEN4_HOST:-0.0.0.0}"
PORT="${QWEN4_PORT:-8080}"
ROCM_ROOT="${ROCM_PATH:-/opt/rocm/core-10.2}"

export ROCM_PATH="$ROCM_ROOT"
export LD_LIBRARY_PATH="$ROCM_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}"
export HERD_SEAM_TRACE="${HERD_SEAM_TRACE:-1}"

# Enable all Qwen4-compatible optimizations on RX 6800 HIP, including all 4 SOTA lines
# aligned 1:1:1:1 to SAW4K4V's KL loss (~0.044-0.060 nats marginal each on Journey to the West pingshu):
#   1. SAW4K4V (turboquant-kv: HERD_TQ_KV=saw4k4v, fixed anchor ~0.057 nats)
#   2. BFLA prefill (RATIO=0.20, MIN_KEYS=256, SINK=2, RECENT=2, TAIL=32 -> ~+0.051 nats)
#   3. HachiWare decode (MIN_KEYS=512, EB_KEEP=0.18, RANK=32/48, SINK=32, RECENT=64 -> ~+0.060 nats; --no-graphs)
#   4. LeapQuant V3 GDN compact state (RANK=4, WINDOW=4 -> ~0.044 nats)
# Plus grouped-moe (measured +10.6% on Qwen4 batch=4 at 165.9 vs 150.0 tok/s),
# batch-copy-draft (HERD_PREFILL_OVER_DECODE=1), resident-trim, stable-checkpoint.
# Vision runs on CPU (0 MiB VRAM) with --vram-reserve-mib 256 so all 10,496/10,496 routed experts fit in VRAM.
# Context is native 1M (1048576), so YaRN scaling is disabled.
export HERD_MODULES="${HERD_MODULES:-turboquant-kv,leapquant-v3,grouped-moe,batch-copy-draft,resident-trim,stable-checkpoint}"
export HERD_TQ_KV="${HERD_TQ_KV:-saw4k4v}"
export HERD_BFLA="${HERD_BFLA:-1}"
export HERD_BFLA_MIN_KEYS="${HERD_BFLA_MIN_KEYS:-256}"
export HERD_BFLA_RATIO="${HERD_BFLA_RATIO:-0.20}"
export HERD_BFLA_SINK="${HERD_BFLA_SINK:-2}"
export HERD_BFLA_RECENT="${HERD_BFLA_RECENT:-2}"
export HERD_BFLA_TAIL="${HERD_BFLA_TAIL:-32}"
export HERD_HACHI="${HERD_HACHI:-1}"
export HERD_HACHI_MIN_KEYS="${HERD_HACHI_MIN_KEYS:-512}"
export HERD_HACHI_EB_KEEP="${HERD_HACHI_EB_KEEP:-0.18}"
export HERD_HACHI_RANK_K="${HERD_HACHI_RANK_K:-32}"
export HERD_HACHI_RANK_V="${HERD_HACHI_RANK_V:-48}"
export HERD_HACHI_SINK="${HERD_HACHI_SINK:-32}"
export HERD_HACHI_RECENT="${HERD_HACHI_RECENT:-64}"
export HERD_LEAP="${HERD_LEAP:-1}"
export HERD_LEAP_RANK="${HERD_LEAP_RANK:-4}"
export HERD_LEAP_WINDOW="${HERD_LEAP_WINDOW:-4}"
export HERD_PREFILL_OVER_DECODE="${HERD_PREFILL_OVER_DECODE:-1}"
export HERD_YARN_FACTOR="${HERD_YARN_FACTOR:-none}"

export PYTHONPATH="$ROOT/third_party/upstream/terminal${PYTHONPATH:+:$PYTHONPATH}"

exec python3 "$ROOT/third_party/upstream/terminal/serve/server.py" \
  --engine strata \
  --config "$CONFIG" \
  --host "$HOST" \
  --port "$PORT"
