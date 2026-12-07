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
# tuned on the Journey to the West pingshu KL golden standard for balanced 1:1:1:1 KL budget:
#   1. SAW4K4V (turboquant-kv: HERD_TQ_KV=saw4k4v)
#   2. BFLA prefill (HERD_BFLA=1, HERD_BFLA_MIN_KEYS=1024, HERD_BFLA_RATIO=0.3333)
#   3. HachiWare decode (HERD_HACHI=1, HERD_HACHI_MIN_KEYS=512, EB_KEEP=0.35, RANK=64/80; requires --no-graphs on Qwen4)
#   4. LeapQuant V3 GDN compact state (leapquant-v3: HERD_LEAP=1, rank=4, window=12)
# Plus grouped-moe, batch-copy-draft (with HERD_PREFILL_OVER_DECODE=1), resident-trim, stable-checkpoint.
# Context is native 1M (1048576), so YaRN scaling is disabled.
export HERD_MODULES="${HERD_MODULES:-turboquant-kv,leapquant-v3,grouped-moe,batch-copy-draft,resident-trim,stable-checkpoint}"
export HERD_TQ_KV="${HERD_TQ_KV:-saw4k4v}"
export HERD_BFLA="${HERD_BFLA:-1}"
export HERD_BFLA_MIN_KEYS="${HERD_BFLA_MIN_KEYS:-1024}"
export HERD_BFLA_RATIO="${HERD_BFLA_RATIO:-0.3333}"
export HERD_HACHI="${HERD_HACHI:-1}"
export HERD_HACHI_MIN_KEYS="${HERD_HACHI_MIN_KEYS:-512}"
export HERD_HACHI_EB_KEEP="${HERD_HACHI_EB_KEEP:-0.35}"
export HERD_HACHI_RANK_K="${HERD_HACHI_RANK_K:-64}"
export HERD_HACHI_RANK_V="${HERD_HACHI_RANK_V:-80}"
export HERD_LEAP="${HERD_LEAP:-1}"
export HERD_LEAP_RANK="${HERD_LEAP_RANK:-4}"
export HERD_LEAP_WINDOW="${HERD_LEAP_WINDOW:-12}"
export HERD_PREFILL_OVER_DECODE="${HERD_PREFILL_OVER_DECODE:-1}"
export HERD_YARN_FACTOR="${HERD_YARN_FACTOR:-none}"

export PYTHONPATH="$ROOT/third_party/upstream/terminal${PYTHONPATH:+:$PYTHONPATH}"

exec python3 "$ROOT/third_party/upstream/terminal/serve/server.py" \
  --engine strata \
  --config "$CONFIG" \
  --host "$HOST" \
  --port "$PORT"
