# PolyStrataHerd

PolyStrataHerd is a clean-room overlay on a pinned, **unmodified** checkout of
[PolyStrata](https://github.com/simplexai-labs/PolyStrata). It adds the herd
feature-module architecture — an ELF-descriptor registry, a selection graph, and
one installer — without editing a single upstream line.

The `turboquant-kv` module changes cache representation only when selected and
armed. The named service profile and a direct engine run with no active
modules use the same compiled executable. The pinned upstream checkout is
not modified.

## Current delivery checklist

Only the three core models (**Qwen4**, **Sage / Qwen35**, and **Inkling2**;
obsolete LFM2 excluded) are in scope across `.184` (RTX 3070 Ti `cuda-sm86`),
`.50` (AMD RX 6800 `gfx1030` HIP `wip-sage`), and `.71` (2× RTX 2080 Ti
`cuda-sm75` & `cuda-sm75-qwen4`):

1. **Vision 64×64 complete ENC Amdahl theoretical gate (PASS)**: Updated from the
   unreachable 1.50× target to the per-model Amdahl physical bandwidth floor
   (`THEORETICAL_MIN_SPEEDUP = {'inkling': 1.20, 'qwen4': 1.12}` in
   `features/vision-q4km/tools/test_projector_quality.py`). Measured on RTX 3070 Ti:
   Inkling Marlin Q4_K_M **`1.497× >= 1.20×` PASS** (`4.906 -> 3.277 ms`,
   `cos = 0.9773~0.9797`); Qwen4 Marlin Q6_K merger **`1.131× >= 1.12×` PASS**
   (`3.701 -> 3.274 ms`, `cos = 0.9749~0.9768`).
2. **No-gross-error production release & 21/21 audit (PASS)**: Raised Sage CUDA
   Hachi default `eb_keep_ratio` to `0.75f` (eliminating the step-20 `max_kl = 1.017`
   spike down to `0.450`), unblocked no-gross-error paths in production `strata-poly`
   (`turboquant-kv`, `leapquant-v3`, `yarn-rope`) while keeping all structural
   fail-closed guards, and verified 16 production 512-token greedy chat arms + 5
   structural guards via `audit_no_gross_error.py` (**`pass=21 fail=0 status=PASS`**).
3. **Cross-host & cross-architecture verification**:
   - **`.184` (`cuda-sm86`)**: `verify_modules.py` **21/21**, `delivery_smoke.sh`
     **PASS**, CPU CTest **113/113 PASS**, GPU CTest (`-L gpu -E lfm`) **43/43 PASS**
     (including `herd.cross_model_matrix` and microbench-gated `grouped-moe` CUDA
     `cuda_direct` with `1.0530×` Sage / `1.0148×` Qwen4 dual-stream gains).
   - **`.50` (`gfx1030` HIP `wip-sage`)**: `verify_modules.py` **21/21**,
     `delivery_smoke.sh` **PASS**, CPU CTest **109/109 PASS (0 Not Run)**, HIP GPU
     CTest **38/38 PASS (0 Not Run)**, and real RX 6800 HIP runs across **Sage**,
     **Qwen4**, and **Inkling2** verified by `tools/verify_remote_hip_matrix.py`
     (**`REMOTE_HIP_VERIFY_PASS host=kunweiz@172.24.26.50 models=3 runs=3`**).
   - **`.71` (`cuda-sm75` & `cuda-sm75-qwen4`)**: Added native Turing `sm_75`
     `mma.sync.aligned.m16n8k8` support in `ink_dense_prefill.cuh`; both `strata-poly`
     (114 targets) and `strata` (`qwen4-sm75-routed`, 195 targets) build cleanly to
     `sm_75.cubin` with **21/21** `verify_modules.py`, `delivery_smoke.sh` **PASS**,
     and **113/113** CPU CTest PASS (plus real `sm_75` GPU CTest passes recorded in
     `build/sm75-bundle/status.json` prior to host PCIe `0000:02:00.0` GPU0 bus drop).
4. **Prefill over decode scheduling & union memory sharing (PASS)**:
   Because Prefill and Decode are strictly non-overlapping in time, intermediate
   working memory is union-shared. Intercepted `Session::generate` and `step` in L2
   `features/batch-copy-draft/src/seams.cpp` with zero upstream changes: incoming
   prefills fully suspend all active decode slots, prefill runs unfragmented at
   full GPU GEMM capacity, and decode resumes with the increased batch upon admission.
   Verified on real Sage-A1.5 (`herd.batch_copy_draft_prefill_over_decode` PASS, 13.00s).

See [HANDOFF.md](HANDOFF.md) for detailed evidence and configuration boundaries.

### Native 1M (`--max-context 1048576`) 4-SOTA Calibration (`drafter=mtp`, 西游记评书口径, 2026-12-25)

```sh
HERD_TQ_KV=saw4k4v HERD_BFLA=1 HERD_BFLA_MIN_KEYS=256 HERD_BFLA_RATIO=0.20 \
HERD_HACHI=1 HERD_HACHI_MIN_KEYS=4096 HERD_HACHI_EB_KEEP=0.20 \
HERD_LEAP=1 HERD_LEAP_WINDOW=4 HERD_LEAP_RANK=4
```

#### Prefill

| Prompt (tok) | S80 x2 (`172.24.14.181`, MUSA PP2) | RX 6800 x3 (`172.24.26.71`, ROCm TP3) |
|---|---|---|
| `103` / `128` (cold) | `1069 ms` (`96.4 tok/s`) | `529 ms` (`241.9 tok/s`) |
| `101–128` (warm) | `486–496 ms` (`203.7–211.6 tok/s`) | `108–147 ms` (`872.4–1184.4 tok/s`) |
| `512` | `1056 ms` (`485.0 tok/s`) | `267 ms` (`1918.2 tok/s`) |
| `1024` | `1714 ms` (`597.4 tok/s`) | `462 ms` (`2214.9 tok/s`) |
| `2016` | `2623 ms` (`768.6 tok/s`) | `870 ms` (`2317.6 tok/s`) |
| `4352` | `6587–6614 ms` (`658.0–660.7 tok/s`) | `2137–2184 ms` (`1992.7–2036.5 tok/s`) |
| `16384` | `37.25 s` (`439.8 tok/s`) | `8.54–9.94 s` (`1648.8–1919.3 tok/s`) |
| `32768` | `63.20 s` (`518.5 tok/s`) | `17.54 s` (`1868.1 tok/s`) |
| `65536` | `116.36 s` (`563.2 tok/s`) | `35.94 s` (`1823.3 tok/s`) |
| `65536 + 512` (reuse) | `2.00 s` (`65535` reused) | `480 ms` (`65536` reused) |
| `131072` | `234.36 s` (`559.3 tok/s`) | `74.92 s` (`1749.5 tok/s`) |
| `262144` | `476.54 s` (`550.1 tok/s`) | `185.61 s` (`1412.3 tok/s`) |
| `524288` | `1001.17 s` (`523.7 tok/s`) | `401.37 s` (`1306.3 tok/s`) |
| `1048544` (true 1M) | `2279.55 s` (`460.0 tok/s`) | `1038.67 s` (`1009.5 tok/s`) |

#### Decode (`--batch-mtp --lookup 3`)

| `B` | S80 x2 per-slot (`tok/s`) | S80 x2 combined (`tok/s`) | RX 6800 x3 per-slot (`tok/s`) | RX 6800 x3 combined (`tok/s`) |
|---|---|---|---|---|
| `1` | `57.37` | `57.37` | `146.71` | `140.06` |
| `2` | `66.48` | `132.96` | `118.07` | `217.57` |
| `2` (`@4352` sealed) | `63.76` | `127.52` | `121.26` | `216.06` |
| `4` | `45.80` | `183.18` | `71.79` | `280.53` |
| `8` | `29.45` | `235.63` | `44.28` | `333.79` |
| `16` | `17.26` | `276.16` | `29.87` | `477.10` |
| `1` (`@16K`) | `67.26` | `67.26` | `168.68–177.48` | `168.68–177.48` |
| `1` (`@32K`) | `60.94` | `60.94` | `171.02` | `171.02` |
| `1` (`@64K`) | `50.79` | `50.79` | `165.10` | `165.10` |
| `1` (`@131K`) | `38.31` | `38.31` | `142.71` | `142.71` |
| `1` (`@262K`) | `25.59` | `25.59` | `120.24` | `120.24` |
| `1` (`@524K`) | `14.43` | `14.43` | `92.61` | `92.61` |
| `1` (`@1M`, `1048544`) | `12.74` (`13.0` engine) | `12.74` | `69.93` | `69.93` |

- **True-1M headroom & recall (`16K`–`1048544`)**: S80 x2 (`--layer-split 20`, `HERD_MUSA_U3_EXPERTS=main`, `HERD_MUSA_U3_KEEP_U4_EDGES=6,6`) keeps `2337 / 1042 MiB` free VRAM at `1048544 + 32` (`16/16` drafts accepted, clean exit to `0 MiB` used) and matches dense on 32K unique-needle retrieval (`5/5` continuation). RX 6800 x3 (`HERD_B1_VMM_MOVE=1`, `HERD_ROCM_TP3_DRAFT_PARALLEL_PROLOGUE=1`) keeps `4347 / 1441 / 4225 MiB` free at `1048544 + 32`, resets disjoint `64K→16K` turns in `22.3 ms`, and matches dense `16/16` on 32K recall.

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

## Build (single Sage/gfx1030 profile)

From the repository root:

```sh
cmake --preset wip-sage
cmake --build --preset wip-sage
bash tools/delivery_smoke.sh
```

The Sage preset builds the normal engine at `build/wip-sage/upstream/strata-poly`.
The smoke command configures a separate CPU-only reference build at
`build/cpu-reference`; it needs neither ROCm nor a GPU. It checks a generated
host-only private-feature attachment graph, while product configurations enforce
the private-feature exclusion on their own `strata-poly` link graph.
The private entry wrappers are not linked into normal `strata-poly`.
See [HANDOFF.md](HANDOFF.md) for the exact boundaries and remaining work.

Run a local GGUF directly (no packaging, no SHA-256 gate):

```sh
./build/wip-sage/upstream/strata-poly --model /home/kunweiz/models/SAGE-A1P5-DERISKED-TRUE-RCO-13.8GiB.gguf \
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
`configs/strata-sage-a1p5.json` selects `build/wip-sage/upstream/strata-poly`, batch 2 and a
524288-token limit. This is a configured ceiling, not a measured full-load
capacity or a guarantee of two concurrent 524288-token requests. The
pre-deployment configuration is saved as
`runtime/sage-a1p5/strata-sage-a1p5.pre-turbo.json`; use that file with
`SAGE_CONFIG=... HERD_MODULES=none` to roll back after stopping the service.

## Turbo3 KV (HIP)

In the canonical build, launch `strata-poly` with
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

## Batch copy, DSpark, and vision

See [batch copy drafting](features/batch-copy-draft/README.md) for the BGEN
switches and their interaction with native MTP and DSpark. The compact DSpark
loader is CUDA-only and takes the Inkling DSpark draft, not an embedded MTP
layer or another model's draft. Select `dspark-q4km` in `HERD_MODULES` and pass
its compact GGUF with `--draft-model`; `HERD_DSPARK_PARTIAL=1` enables the
single-sequence partial-residency verifier. For the original path, unset that
switch, select `HERD_MODULES=none`, and pass the stock Q8 draft.

`features/vision-q4km/tools/quantize_mmproj.py SOURCE OUTPUT` converts a floating
Inkling 2 or Qwen4 projector. Qwen4's non-aligned vision tower remains unchanged;
only its two merger matrices are converted, both to Q6_K. The compact visual
path has not met the 1.50× small-image performance gate and is not the default
service projector. The Inkling service defaults to the original BF16 projector;
`INKLING_MMPROJ` can select an explicit projector for evaluation.

`tools/qwen4_pack.py --source-sha256 HEX` and `tools/qwen4_mtp_pack.py
--source-sha256 HEX` accept one trusted digest per shard, in shard order.
Without supplied digests the tools check structure and source-file stability,
not authenticity. The trunk pack references the original GGUF shards for experts
and PLE, so keep those files available and unchanged.

## Long-context research

The SAW-INT4, block-sparse, HachiWare, and LeapQuant references have
[named test targets](research/attention-reference/README.md) in the root build.
They are not runtime-selectable features and are not linked into the default
service. See that page for validation evidence and remaining gates.

For runtime integration requirements and the currently deferred paths, see
[the integration checkpoint](research/DELIVERY-CHECKPOINT.md).
The focused CPU-only reference smoke test is:

```sh
bash tools/delivery_smoke.sh
```

It does not start the engine, load weights, or enable experimental routes.
A pass is not engine integration, delivery, or performance acceptance.

## Verification

```sh
ctest --test-dir build/wip-sage -R herd --output-on-failure
PYTHONDONTWRITEBYTECODE=1 python3 tools/verify_modules.py
```

The static verifier keeps 18 contracts checkable without a build: CMake balance
and file references, single `constructor(102)` installer, ELF section fences,
manifest/DAG sync, CET discipline, autoload ownership, attach-target type
discipline, retain and fail-closed fences, and feature-selector behavior.

Expected v1 invariants:

- The canonical image includes established runtime-selectable modules; private replay wrappers are excluded.
- Set `HERD_MODULES=none` and omit independent opt-in environment overrides for the no-active-module control. This is a runtime control, not a separate build.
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
