#!/usr/bin/env bash
# CPU-only smoke test for isolated references; not a runtime delivery gate.
set -euo pipefail

if [[ $# != 1 ]]; then
    printf 'usage: bash tools/delivery_smoke.sh DEDICATED_CPU_BUILD_DIRECTORY\n' >&2
    exit 2
fi
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
build=$(realpath -m -- "$1")
pin=$(git -C "$root" rev-parse HEAD:third_party/upstream)
[[ $(git -C "$root/third_party/upstream" rev-parse HEAD) == "$pin" ]]
[[ -z $(git -C "$root/third_party/upstream" status --porcelain) ]]

cd "$root"
export PYTHONDONTWRITEBYTECODE=1
# Scoped guard: the private engine/replay subdirectories stay opt-in.
python3 - <<'PY'
import re
from pathlib import Path

source = Path("features/CMakeLists.txt").read_text()
for flag, path in {
    "HERD_BUILD_KV_P1_TRACE": "kv-runtime/p1-trace",
    "HERD_BUILD_BFLA_STAGE1_REPLAY": "bfla-v2/private",
    "HERD_BUILD_LEAP_GDN_PAIR_REPLAY": "leapquant-v3/private",
    "HERD_BUILD_HACHI_CAPTURE_REPLAY": "hachiware/private",
}.items():
    setting = rf'^option\({flag}\s+"[^"]+"\s+OFF\)'
    entry = rf'add_subdirectory\({re.escape(path)}\)'
    # Check this pinned file's guard layout: no alternate occurrence may
    # link the replay directory outside its explicit opt-in branch.
    head = f"if({flag})\n"
    if (not re.search(setting, source, re.M) or source.count(head) != 1
            or len(re.findall(entry, source)) != 1
            or not re.search(entry, source.split(head)[1].split("\nendif()", 1)[0])):
        raise SystemExit(f"private route is not explicitly default-off: {flag}")
PY

cmake -S research/attention-reference -B "$build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS_RELEASE=-O3 -DBUILD_TESTING=ON \
    -DHERD_SAW_ENABLE_HIP=OFF -DHERD_LEAPQUANT_HIP_REFERENCE=OFF
cmake --build "$build" --parallel 1 --target \
    herd-kv-q51-prepared-projection-test herd-kv-layer-self-read-test \
    herd-bfla-reference-test herd-hachiware-q57-next-read-test \
    herd-leapquant-p19-canonical-finish-test herd-leapquant-cold-stock-splice-plan-test
ctest --test-dir "$build" --output-on-failure --no-tests=error \
    -R '^herd\.(kv_q51_prepared_projection|kv_layer_self_read|block_sparse_reference|hachiware_q57_next_read|leapquant_p19_canonical_finish|leapquant_cold_stock_splice_plan)$'
python3 features/kv-runtime/p1-trace/native_saw_q51_packed_oracle_test.py
python3 features/bfla-v2/private/stage3_q400_same_run_test.py
python3 tools/polystrata_baseline_test.py
python3 tools/bench_modules_test.py
printf 'REFERENCE_SMOKE_PASS scope=isolated-cpu-baseline-only\n'
