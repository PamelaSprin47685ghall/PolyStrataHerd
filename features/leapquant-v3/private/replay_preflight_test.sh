#!/usr/bin/env bash
# CPU-only: every branch rejects before opening an engine or touching a GPU.
set -euo pipefail
exe=$(realpath "${1:?pass the isolated Leap replay executable}")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
printf '2,3\n' > "$tmp/prompt"
python3 - "$tmp/forced" <<'PY'
import sys
with open(sys.argv[1],"w") as f:
    f.write(",".join(str(i) for i in range(32))+"\n")
PY
pr=$(sha256sum "$tmp/prompt"); pr=${pr%% *}
fr=$(sha256sum "$tmp/forced"); fr=${fr%% *}
clean=(env -i "PATH=$PATH" "LD_LIBRARY_PATH=${LEAP_TEST_ROCM:-/opt/rocm/core-10.2}/lib")
args=(--model "$tmp/nonexistent-model" --layer 0 --prompt "$tmp/prompt" --prompt-count 2
      --prompt-sha256 "$pr" --forced "$tmp/forced" --forced-sha256 "$fr"
      --logits-out "$tmp/logits" --state-out "$tmp/state")
expect_fail() {
  local pattern=$1; shift
  local status=0
  "$@" >"$tmp/stdout" 2>"$tmp/stderr" || status=$?
  test "$status" -eq 1
  grep -Fq "$pattern" "$tmp/stderr"
  test ! -e "$tmp/logits" && test ! -e "$tmp/state"
}
expect_fail 'require explicit' "${clean[@]}" "$exe" --serve
expect_fail 'require one STRATA_GPU_EXPERTS pin' "${clean[@]}" "$exe" "${args[@]}"
expect_fail 'admits no other STRATA_/HERD_ options' "${clean[@]}" STRATA_GPU_EXPERTS=9500 HERD_MODULES=all "$exe" "${args[@]}"
bad=("${args[@]}"); bad[3]=3
expect_fail 'invalid GDN layer' "${clean[@]}" STRATA_GPU_EXPERTS=9500 "$exe" "${bad[@]}"
bad=("${args[@]}"); bad[9]=$(printf '%064d' 0)
expect_fail 'raw token artifact SHA-256 mismatch' "${clean[@]}" STRATA_GPU_EXPERTS=9500 "$exe" "${bad[@]}"
expect_fail 'regular single-file model' "${clean[@]}" STRATA_GPU_EXPERTS=9500 "$exe" "${args[@]}"
printf 'PASS six private Leap preflight negatives (no GPU)\n'
