#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
FEATURE="$ROOT/features/vision-q4km"
CUDA_ARCH="${CUDA_ARCH:-86}"
MODE=""
while (($#)); do
  case "$1" in
    --cuda|--cpu|--all)
      [[ -z "$MODE" ]] || { echo "choose one of --cuda, --cpu, --all" >&2; exit 2; }
      MODE="${1#--}"; shift ;;
    --arch)
      (($# >= 2)) || { echo "--arch requires a value" >&2; exit 2; }
      CUDA_ARCH="$2"; shift 2 ;;
    --arch=*) CUDA_ARCH="${1#*=}"; shift ;;
    *) echo "usage: $0 [--cuda|--cpu|--all] [--arch N]" >&2; exit 2 ;;
  esac
done
MODE="${MODE:-all}"
[[ "$CUDA_ARCH" =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "invalid CUDA architecture: $CUDA_ARCH" >&2; exit 2; }
command -v cmake >/dev/null
command -v ninja >/dev/null
# --fresh migrates caches created when the source root was upstream directly.
cmake_source_args() {
  local cache="$1/CMakeCache.txt"
  if [[ -f "$cache" ]] && ! grep -Fxq "CMAKE_HOME_DIRECTORY:INTERNAL=$FEATURE" "$cache"; then
    printf '%s\n' --fresh
  fi
}
build_cpu() {
  local dir="$ROOT/build/vision-cpu"
  local -a source_args
  mapfile -t source_args < <(cmake_source_args "$dir")
  cmake "${source_args[@]}" -S "$FEATURE" -B "$dir" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER="${CXX:-g++}" \
    -DSTRATA_VISION_CUDA=OFF -DSTRATA_PORTABLE=OFF
  cmake --build "$ROOT/build/vision-cpu" --target strata-vision --parallel "${JOBS:-$(nproc)}"
  ln -sfn bin/strata-vision "$ROOT/build/vision-cpu/strata-vision"
}
build_cuda() {
  local host="${CUDAHOSTCXX:-${CXX:-g++-15}}"
  command -v "$host" >/dev/null || { echo "CUDA host compiler not found: $host" >&2; exit 1; }
  local dir="$ROOT/build/vision-cuda-sm86"
  local -a source_args
  mapfile -t source_args < <(cmake_source_args "$dir")
  cmake "${source_args[@]}" -S "$FEATURE" -B "$dir" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER="$host" -DCMAKE_CUDA_HOST_COMPILER="$host" \
    -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" -DSTRATA_VISION_CUDA=ON -DSTRATA_PORTABLE=OFF
  cmake --build "$ROOT/build/vision-cuda-sm86" --target strata-vision --parallel "${JOBS:-$(nproc)}"
  ln -sfn bin/strata-vision "$ROOT/build/vision-cuda-sm86/strata-vision"
}
case "$MODE" in
  cuda) build_cuda ;;
  cpu) build_cpu ;;
  all) build_cuda; build_cpu ;;
esac
