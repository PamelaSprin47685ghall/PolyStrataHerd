#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="${INKLING_CONFIG:-$ROOT/configs/strata-inkling2-mini-cuda.json}"
HOST="${INKLING_HOST:-127.0.0.1}"
PORT="${INKLING_PORT:-8080}"
VISION="${INKLING_VISION:-cpu}"
DSPARK="${INKLING_DSPARK:-0}"
MMPROJ="${INKLING_MMPROJ:-/home/kunweiz/models/inkling2/mmproj-Inkling-2-Mini-Q4_K_M.gguf}"
DSPARK_MODEL="${INKLING_DSPARK_MODEL:-/home/kunweiz/models/inkling2/dspark-Inkling-2-Mini-Q4_K_M-poly.gguf}"
case "$VISION" in off|cpu|gpu) ;; *) echo "INKLING_VISION must be off, cpu, or gpu" >&2; exit 2;; esac
case "$DSPARK" in 0|1) ;; *) echo "INKLING_DSPARK must be 0 or 1" >&2; exit 2;; esac
[[ -x "$ROOT/build/cuda-sm86/upstream/strata-poly" ]] || { echo "Inkling engine missing" >&2; exit 1; }
export HERD_MODULES="${HERD_MODULES:-none}"
if [[ "$DSPARK" == 1 && "$DSPARK_MODEL" == *Q4_K_M* ]]; then
  case ",$HERD_MODULES," in
    *,dspark-q4km,*) ;;
    *,none,*) HERD_MODULES=dspark-q4km ;;
    *) HERD_MODULES="${HERD_MODULES:+$HERD_MODULES,}dspark-q4km" ;;
  esac
  export HERD_MODULES
fi
export PYTHONPATH="$ROOT/third_party/upstream/terminal${PYTHONPATH:+:$PYTHONPATH}"
# Config is copied so independent environment switches never mutate the checked-in defaults.
TMP_CONFIG="$(mktemp "${TMPDIR:-/tmp}/inkling-config.XXXXXX.json")"
trap 'rm -f "$TMP_CONFIG"' EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
/usr/bin/python3 - "$CONFIG" "$TMP_CONFIG" "$VISION" "$DSPARK" "${INKLING_CONTEXT:-4096}" "${INKLING_KV:-q8_0}" "${INKLING_VRAM_RESERVE_MIB:-768}" "$MMPROJ" "$DSPARK_MODEL" <<'PY'
import json,sys
src,dst,mode,draft,context,kv,reserve,mmproj,dspark_model=sys.argv[1:]
cfg=json.load(open(src))
cfg['args'][cfg['args'].index('--max-context')+1]=context
cfg['args'][cfg['args'].index('--kv')+1]=kv
cfg['args'][cfg['args'].index('--vram-reserve-mib')+1]=reserve
if mode == 'off': cfg.pop('vision',None)
else:
    cfg['vision']['gpu'] = mode == 'gpu'
    cfg['vision']['mmproj'] = mmproj
if draft == '1': cfg['args'] += ['--draft-model',dspark_model]
json.dump(cfg,open(dst,'w'))
PY
/usr/bin/python3 "$ROOT/third_party/upstream/terminal/serve/server.py" --engine strata --config "$TMP_CONFIG" --host "$HOST" --port "$PORT"
