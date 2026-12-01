# PolyStrataHerd

PolyStrataHerd is a clean-room overlay on a pinned, **unmodified** checkout of
[PolyStrata](https://github.com/simplexai-labs/PolyStrata). It adds the herd
feature-module architecture — an ELF-descriptor registry, a selection graph, and
one installer — without editing a single upstream line.

Version 1 defaults to **no active feature**. The optional `turboquant-kv`
module replaces Qwen35's attention V cache with Turbo3 and retains Q8 keys when explicitly built
and selected; it never edits the pinned upstream checkout. `HERD_FEATURES=none`
keeps the official engine path.

## Layers

```
L0  third_party/upstream (PolyStrata, submodule, read-only)  +  Dobby (FetchContent, pinned)
L1  (reserved) pure libraries
L2  features/       on-demand modules; hook compile flags applied here
L3  products        attach features themselves via herd_attach_features(<executable>)
```

`features/core` is the kernel: `herd::Seam`, `herd::ModuleDesc`, the selector, the
loader, and the registry. It includes no upstream header and links no product
library — the probe TU in `features/core/probes/` names only its own functions.

## Configure and build (RX 6800 / gfx1030)

```sh
cmake -S . -B build -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_HIP_ARCHITECTURES=gfx1030 \
      -DCMAKE_PREFIX_PATH=/opt/rocm/core-10.2 \
      -DSTRATA_ENABLE_HIP=ON \
      -DSTRATA_BUILD_POLY=ON \
      -DSTRATA_BUILD_TESTS=OFF
cmake --build build --target strata-poly
```

`CMAKE_HIP_ARCHITECTURES` must be set by the superproject: the engine defaults to
`gfx1100` when it is empty, and a binary built for another architecture is refused
at runtime. `STRATA_BUILD_TESTS=OFF` is the default here because the upstream suite
compiles the whole GPU tree; enable it only for a host-only subset.

The engine calls `find_package(hip CONFIG REQUIRED)`, and ROCm keeps its config
files under `<prefix>/lib/cmake/{hip,hipblas,rocblas}`. When ROCm lives outside a
default prefix, configure stops with "Could not find a package configuration file
provided by hip". The root `CMakeLists.txt` probes `$ROCM_PATH`, `/opt/rocm`,
`/opt/rocm/core-*` and `/opt/rocm-*` and appends the first one that carries
`lib/cmake/hip/hip-config.cmake`, so no extra flag is needed on this machine; a
`-DCMAKE_PREFIX_PATH=<rocm root>` or `-Dhip_DIR=<root>/lib/cmake/hip` still wins.

Run a local GGUF directly (no packaging, no SHA-256 gate):

```sh
./build/upstream/strata-poly --model /home/kunweiz/models/SAGE-A1P5-DERISKED-TRUE-RCO-13.8GiB.gguf \
    --max-context 32768 --batch 2 --kv q8_0 --vram-reserve-mib 1024
```

Or serve OpenAI / Anthropic-compatible HTTP endpoints via the official frontend
(`third_party/upstream/terminal/serve/server.py`) after extracting the offline
tokenizer from the GGUF into `runtime/sage-a1p5/tokenizer`:

```sh
PYTHONPATH=third_party/upstream/terminal python3 third_party/upstream/terminal/tools/strata_tokenizer.py \
    --gguf /home/kunweiz/models/SAGE-A1P5-DERISKED-TRUE-RCO-13.8GiB.gguf \
    --out runtime/sage-a1p5 --check
./scripts/serve-sage-a1p5.sh
```

The local Sage launcher selects Turbo4 K / Turbo3 V and YaRN factor 2.0
by default. It also requests stable-checkpoint and resident-trim when their
names are found in the configured binary. The checked-in
`configs/strata-sage-a1p5.json` selects the Turbo build, batch 2 and a
524288-token limit. This is a configured ceiling, not a measured full-load
capacity or a guarantee of two concurrent 524288-token requests. The
pre-deployment configuration is saved as
`runtime/sage-a1p5/strata-sage-a1p5.pre-turbo.json`; use that file with
`SAGE_CONFIG=... HERD_MODULES=none` to roll back after stopping the service.

## Turbo3 KV (HIP)

Build with `-DHERD_FEATURES=turboquant-kv`, then launch `strata-poly` with
`HERD_MODULES=turboquant-kv` and `--kv q8_0`. The latter selects the upstream
Qwen35 cache path; the module stores keys in Q8 and values in Turbo3 and uses
its own attention kernel.
The default runtime selection remains off. The module requires a `qwen35moe`
model and a head dimension of 256. Its 128-value, 50-byte blocks,
rotation and centroids follow Atomic Engine `dev` commit `fa190d7`; the MIT
notice is in `features/turboquant-kv/LICENSE.atomic`. KV is lossy. In a four-row
teacher-forced Sage check with 10,000 identical frozen experts and graphs off,
mean KL against Q8 K/V was 0.543, maximum KL 1.238, and top-1 matched 3/4 rows.
This is a small diagnostic, not a general quality result. On the same hardware,
`--check-batch 2` matched four generated tokens per sequence against individual
runs; it is not a long-context or performance acceptance test.

Resident Turbo3 attention uses split-K blocks that fuse Q8 key scoring,
stable online softmax, and Turbo3 value accumulation in the rotated basis.
A merge combines the partial softmax states and applies the inverse
Walsh–Hadamard transform once per output. Short contexts and the diagnostic
Q8-value mode retain the separate score/softmax/value path. The streaming
path has its own chunked implementation.

Run `herd-turbo3-codec-test` and `herd-turbo3-attention-test` on gfx1030.
`herd-sage-logits` captures teacher-forced model logits with identical command
arguments under `HERD_MODULES=none` and `HERD_MODULES=turboquant-kv`;
`features/turboquant-kv/tests/compare_logits.py` compares the files' KL and
top-1 agreement. These diagnostics require a HIP build with
`HERD_BUILD_TESTS=ON` and the model file.

## Long-context research

The SAW-INT4, block-sparse, HachiWare, and LeapQuant references have an
[isolated test entry point](research/attention-reference/README.md).
They are not runtime-selectable features and are not linked into the default
service. See that page for validation evidence and remaining gates.

For runtime integration requirements and the currently deferred paths, see
[the integration checkpoint](research/DELIVERY-CHECKPOINT.md).
The focused CPU-only reference smoke test is:

```sh
bash tools/delivery_smoke.sh /tmp/herd-delivery-cpu
```

It does not start the engine, load weights, or enable experimental routes.
A pass is not engine integration, delivery, or performance acceptance.

## Verification

```sh
ctest --test-dir build -R herd --output-on-failure
PYTHONDONTWRITEBYTECODE=1 python3 tools/verify_modules.py
```

The static verifier keeps 18 contracts checkable without a build: CMake balance
and file references, single `constructor(102)` installer, ELF section fences,
manifest/DAG sync, CET discipline, autoload ownership, attach-target type
discipline, retain and fail-closed fences, and feature-selector behavior.

Expected v1 invariants:

- `HERD_FEATURES=default` leaves `turboquant-kv` disabled by default.
- With `HERD_FEATURES=none`, both `herd_modules` and `herd_seams` contain only their anchors.
- `HERD_SEAM_TRACE=1` prints `no seams in this image; nothing to install` when no module is linked.
- `ctest -R herd` covers the module loader, registry, orphan seam and probe; an enabled HIP build also adds Turbo3 codec and attention tests.

## Environment

| Variable | Meaning |
| --- | --- |
| `HERD_MODULES` | load spec (`default`, `all`, `none`, `a,b`, `all,-x`) |
| `HERD_NO_AUTOLOAD` | keep the registry open at `main()` (tests only) |
| `HERD_SEAM_TRACE` | print seam activity |

## Fences (each has a measured failure behind it)

1. `OBJECT`, never `STATIC`, for a module whose only role is a linker section.
2. Descriptor sections hold `[1]` arrays, `aligned(8)`, plus a null anchor, and
   `HERD_ATTR_RETAIN` where available.
3. One installer at `constructor(102)`; no registrars at `constructor(101)`.
4. Atomic spinlock with no dynamic initialization in the kernel.
5. Hook flags are directory-scoped, so `src/` and a vendored `ggml/src/` cannot
   leak into each other.
6. `herd_attach_features()` refuses `STATIC` and `OBJECT` targets, and there is no
   linkable aggregate: CMake does not propagate object libraries through an
   interface target.
7. Required CMake arguments are tested with `DEFINED` and empty-string checks, not
   truthiness, so a legal `OFF` is not read as missing.
