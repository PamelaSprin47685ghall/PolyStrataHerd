#!/usr/bin/env bash
# CPU-only: always supply a nonexistent model; no hook is installed.
set -euo pipefail
exe=$(realpath "${1:?pass private linked projected-input observer}")
prefix=$(realpath "${2:?pass pinned 57-token prefix}")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
[[ $(sha256sum "$prefix" | cut -d' ' -f1) == 33e534cc01118457ee0a4fa646e3fffc7514b9ce7b0c3a8746adcde1c6d2581a ]]
clean=(env -i PATH=/usr/bin:/bin "LD_LIBRARY_PATH=${LEAP_TEST_ROCM:-/opt/rocm/core-10.2}/lib")
args=(--model "$tmp/nonexistent-model" --prefix "$prefix" --out "$tmp/not-created")
reject() {
    local text=$1; shift
    local status=0
    "$@" >"$tmp/stdout" 2>"$tmp/stderr" || status=$?
    [[ $status == 1 ]]
    grep -Fq "$text" "$tmp/stderr"
    [[ ! -e "$tmp/not-created" && ! -s "$tmp/stdout" ]]
}
reject 'explicit' "${clean[@]}" "$exe" --serve
reject '9500-expert pin' "${clean[@]}" "$exe" "${args[@]}"
reject 'requires only STRATA_GPU_EXPERTS=9500' "${clean[@]}" STRATA_GPU_EXPERTS=9200 "$exe" "${args[@]}"
reject 'requires only STRATA_GPU_EXPERTS=9500' "${clean[@]}" STRATA_GPU_EXPERTS=9500 HERD_MODULES=all "$exe" "${args[@]}"
cp "$prefix" "$tmp/alt-prefix"
chmod u+w "$tmp/alt-prefix"
# Preserve size and canonical shape, changing exactly one first decimal digit.
python3 - "$tmp/alt-prefix" <<'PY'
from pathlib import Path
import sys
p=Path(sys.argv[1]);b=bytearray(p.read_bytes())
b[0] = 0x39 if b[0]!=0x39 else 0x38
p.write_bytes(b)
PY
bad=("${args[@]}"); bad[3]="$tmp/alt-prefix"
reject 'raw token artifact SHA-256 mismatch' "${clean[@]}" STRATA_GPU_EXPERTS=9500 "$exe" "${bad[@]}"
mkdir "$tmp/existing"
printf 'preserve\n' >"$tmp/existing/sentinel"
bad=("${args[@]}"); bad[5]="$tmp/existing"
reject 'output must be fresh' "${clean[@]}" STRATA_GPU_EXPERTS=9500 "$exe" "${bad[@]}"
[[ $(<"$tmp/existing/sentinel") == preserve ]]
# Reaching this exact rejection proves preflight verified the host link-wrap
# address identity and untouched GDN entry BEFORE trying to open any model.
reject 'explicit regular single-file model' "${clean[@]}" STRATA_GPU_EXPERTS=9500 "$exe" "${args[@]}"
printf 'PASS projected observer host linkage/preflight negatives (no model or GPU)\n'
