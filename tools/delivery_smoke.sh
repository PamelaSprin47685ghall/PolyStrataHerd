#!/usr/bin/env bash
# CPU-only smoke test for isolated references; not a runtime delivery gate.
set -euo pipefail

if [[ $# != 0 ]]; then
    printf 'usage: bash tools/delivery_smoke.sh (uses the CPU reference build)\n' >&2
    exit 2
fi
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
build="$root/build/cpu-reference"
pin=$(git -C "$root" rev-parse HEAD:third_party/upstream)
[[ $(git -C "$root/third_party/upstream" rev-parse HEAD) == "$pin" ]]
[[ -z $(git -C "$root/third_party/upstream" status --porcelain) ]]

cd "$root"
export PYTHONDONTWRITEBYTECODE=1
cmake -S "$root" -B "$build" -G Ninja -DHERD_CPU_REFERENCE=ON -DCMAKE_BUILD_TYPE=Release
# Check a generated host-only attachment graph with the real private feature
# enabled; actual strata-poly attachments are separately fenced at configure.
product=$(ninja -C "$build" -t query herd-reference-product)
if grep -Eq 'herd_feature_kv-p1-trace' <<<"$product"; then
    printf 'private experiment linked into normal strata-poly\n' >&2
    exit 1
fi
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
