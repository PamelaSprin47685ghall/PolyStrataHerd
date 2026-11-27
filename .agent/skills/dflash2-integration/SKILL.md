# DFlash2 production integration (PolyStrataHerd)

Owns one decision: how a DFlash2 draft model reaches the **shipped**
`strata-poly` decode loop without editing `third_party/upstream`.

## What upstream already has (verified by inspection, 2026-11-26)

| Fact | Where | Consequence |
|---|---|---|
| Upstream DFlash2 drafter, hard-wired to one model shape | `engine/include/strata/core/dflash2.hpp`, `engine/src/core/dflash2.cpp`, `engine/src/kernels/cuda/dflash2.cu`; `load()` ends with `N_ != 2560 \|\| L_ > 8 \|\| window_ + 16 > kRing` → `"not the Flash-Next drafter this engine was written for"` | It is written for `incoai/Qwen3.8-Flash-Next-DFlash2` (hidden 2560, 5 layers, inter 7680, 5 taps). The selected Qwen3.6 drafter is hidden 2048, 6 layers, inter 6144, 8 taps, so `load()` refuses it and no repack can change that. `features/dflash2/forward/*` therefore does **not** duplicate this code: it is the only implementation that can run the selected checkpoint. |
| Compiled for CUDA **and** HIP builds | `cmake/strata_gpu_engine.cmake:12,97,313` — "exists in the CUDA and HIP builds; the Metal and SYCL builds compile without it" | True of the upstream implementation, and only relevant if that implementation is ever used — which it cannot be for this checkpoint. The gfx1030 build already has the local HIP kernels (`forward/*.hip`), so no kernel port is needed either way; the statement is recorded to stop a future reader from re-deriving the CMake condition, not as an argument for linking upstream code. |
| Drafter weight format: GGUF, read directly | `features/dflash2/loader/src/loader.cpp` (asserts `general.architecture == "dflash"` plus 14 geometry keys, `rope.freq_base`, eps, `causal=false`, the eight `target_layers`, all six sliding-window flags; accepts tensor types 12/14/0 only) | The selected drafter needs **no packing step**: it is already a GGUF the local loader reads. The upstream `q4_`/Q8_0-vs-Q4_0 pack path belongs to the Flash-Next drafter and is irrelevant here. Do not confuse the two: **Q4_0 is not Q4_K_M**, and the selected file is real Q4_K_M (`Q4_K ×54`, `Q6_K ×4`, `F32 ×38`, `file_type=15`), so the user's Q4_K_M requirement is met by the asset itself rather than by a Q4_0 approximation. |
| Reference round API (upstream shape) | `draft(taps_dev, n_new, pos0, anchor, drafts, probs, err)`, `draft_launch`/`draft_finish`, `context`/`context_async`/`context_wait`, `prepare`, `set_max_drafts`, `begin_request`, `note_rows` | This is upstream's vocabulary, not a callable interface for us: the selected checkpoint cannot enter `Dflash2Drafter` at all. Read it as the protocol a round needs — request start, prepare, per-round context for committed rows, draft, verify — and check what `features/dflash2/driver` already names before inventing different names. |
| Taps requirement (upstream shape) | `draft()` takes `float taps_dev [n][5 * n_embd]` from 5 tap layers; buffer must be the same device pointer every call (graphs captured on it) | That is the Flash-Next contract (5 taps, hidden 2560). The selected Qwen3.6 drafter takes **8** taps of hidden 2048, projected by `fc.weight[16384, 2048]`, so the local forward stack owns its own persistent per-slot taps buffer; the upstream buffer rule carries over in spirit only (allocate once per slot, reuse every round), not as a call signature. |
| Only consumer today | `engine/src/program/generate.cpp` (`--draft dflash2`, `STRATA_BATCH_DF2`, `STRATA_DF2_*`) | That is the **strata**, not the **poly** generation loop. |
| Poly has no drafter | `engine/src/poly/qwen35.cpp` has zero `Dflash2`/`dflash`/`drafter` matches; grep over `engine/src/poly` for `Dflash2Drafter` finds nothing | This is the entire integration gap. `strata-poly` cannot select DFlash2 today. |

The drafter checkpoint is **already chosen and on disk**:
`/home/kunweiz/models/dflash2-qwen36-35b-a3b/Qwen3.6-35B-A3B-DFlash2-Q4_K_M.gguf`
(314,976,448 B, `sha256=cd3c4e70…7541`, matching the HF cache's LFS hash, so the download is
complete; the same repo also holds BF16 and IQ3_M). Its metadata is `general.architecture =
dflash`, hidden 2048, 6 layers, inter 6144, heads 32/kv 8/head_dim 128, `sliding_window=2048`
on all six layers, `target_layers=[2,7,12,17,23,28,33,38]`, vocab 248320, fused from
`Qwen/Qwen3.6-35B-A3B`.

Compatibility with SAGE-A1P5 is established **statically**, by field comparison only: hidden
2048 equals the target's `embedding_length`; the eight tap layers are present in a 40-layer
stack; vocab 248320 and `bos 248044 / eos 248046` match; tokenizer pre is `qwen35` on both
sides. The real checkpoint has also passed local loader, weight assembly and CPU forward
smoke checks. Those checks do **not** establish numerical parity with an independent
implementation, GPU parity, or draft quality. Three separate questions must stay separate:

1. **Shape/vocabulary compatibility** — static, checked from the GGUF headers (above).
2. **Loader acceptance** — checked at run time against the real file, including tensor
   payload bounds/overlap validation, and followed by weight assembly and a CPU forward smoke.
   This is an execution check, not an independent numerical reference.
3. **Draft quality** — acceptance rate, KL against the no-draft baseline and speed: entirely
   unmeasured. This is the real remaining risk, and no amount of header comparison reduces it.

## Decision

Implement the drafter inside `features/dflash2/forward/*` and drive it from a poly seam.
Those files are **not** a duplicate of upstream, they are the only implementation that can
run this checkpoint: upstream `Dflash2Drafter` refuses it at `load()` (`N_ != 2560`). Keep the
whole local stack, in its present roles:

- `loader/` — reads the GGUF above directly; no packing step and no intermediate format.
- `forward/{attention,conv,elementwise,model,projection}` — the HIP forward for 6 layers,
  8 taps, hidden 2048 (`fc.weight[16384, 2048]`).
- `selector/`, `sampling/`, `state/` — selector codebooks (`rank 256`, `top_k 16`) and row
  bookkeeping for the speculative round.
- `taps/` — `engine_capture.cpp` already validates the target as `n_embd 2048`, `n_layer 40`,
  `lo 0`, i.e. it assumes this exact target; `taps.hip` collects the activations.
- `driver/` — `engine_window.hpp` verifies a window against the live poly engine; the window
  driver owns round bookkeeping.

Upstream host code is still worth reading for the round protocol (`begin_request`,
`prepare`, `context`/`note_rows`, `set_max_drafts`, verify-and-`keep`), but its pack format,
tap width and admission checks do not transfer.

## Seam shape (next delivery)

`features/<name>/` with `herd_declare_feature(... HOOK_UPSTREAM_TUS src/poly/qwen35.cpp
src/poly/engine.cpp)`:

1. Hook the poly decode step that produces token logits (same TU pair as
   `features/turboquant-kv`), plus a read-only tap capture on **eight** layers —
   `{2,7,12,17,23,28,33,38}` — of hidden width 2048, matching the checkpoint's
   `target_layers` and `fc.weight[16384, 2048]`.
2. On the first request of a slot: allocate one persistent taps buffer, then the local
   round start (`begin_request`-equivalent), `prepare(taps_dev)`, `set_max_drafts`.
3. Per round: `context`/`note_rows` for committed rows, then the local drafter's `draft()`;
   hand the drafts to the existing `Engine::window(...)` verify and `keep(matched)`.
4. Switch off ⇒ bit-identical to the zero-patch baseline (mandatory gate).
5. The existing `--draft-model FILE` is an MTP input, not a DFlash2 route. A
   future integration must identify a DFlash GGUF before native MTP loading,
   preserve existing MTP behavior, and reject unsupported combinations by name;
   the exact user-facing routing remains to be designed. `dflash2_pack.py` is
   not part of the selected checkpoint's flow.

## Gates before claiming production

- Off-switch: `HERD_FEATURES=none` binary is bit-identical to the official build.
- On-switch numeric: KL + top1 against the no-draft baseline, acceptance rate recorded
  (never assumed), and every accepted row re-verified against the target's own logits.
- Speed: AGENTS §4 protocol — 512 tokens, all 511 intervals, single stream and 2-way
  concurrency, cold start included.

## Open verification

**Static facts, established by reading files or headers (not by running anything):**

- The asset exists and is complete: `Qwen3.6-35B-A3B-DFlash2-Q4_K_M.gguf`, 314,976,448 B,
  `sha256=cd3c4e70…7541`, equal to the hash recorded in its HF cache metadata.
- Its header is the one `loader.cpp` demands: `dflash` architecture, 6 blocks, hidden 2048,
  inter 6144, 32/8 heads, head_dim 128, `block_size 8`, `conv_kernel_size 2`,
  `conv_group_size 16`, `selector_rank 256`/`top_k 16`, `sliding_window 2048`,
  `context_length 262144`, `rope.freq_base 1e7`, `causal=false`,
  `target_layers [2,7,12,17,23,28,33,38]`, 96 tensors in a Q4_K/Q6_K/F32 mix.
- `features/dflash2/CMakeLists.txt` declares 15 plain `add_library(... STATIC ...)` targets
  and **no** `herd_declare_feature` / `HOOK_UPSTREAM_TUS`, so the module is outside the herd
  switchboard and is not attached to `strata-poly`. This is the wiring gap, and it is code
  work, not a research question.
- Upstream drafter symbols are absent from the shipped product:
  `nm -C build/upstream/strata-poly | grep -ci dflash2` = 0 and
  `nm -C --defined-only build/upstream/libstrata_core.a` = 0, because
  `engine/cmake/strata_gpu_engine.cmake:313` puts `src/core/dflash2.cpp` in `strata_engine`,
  which poly does not link. That fact *blocks the upstream-drafter route* and says nothing
  against the local forward stack, which brings its own sources and needs no upstream symbol.

**Runtime checks still open:**

- Compare the real-weight CPU forward against an independent known-good reference, and
  compare GPU output to that reference. The CPU smoke ran a deterministic forward twice
  using real Q4_K/Q6_K weights and checked finite, identical results; it does not prove parity.
- Tap capture on layers `{2,7,12,17,23,28,33,38}` of the poly engine — are the eight
  activations the drafter expects, in the order `fc` was fused with?
- Acceptance rate, KL and top1 against the no-draft baseline; then AGENTS §4 speed
  (512 tokens, all 511 intervals, single stream and 2-way concurrency, cold start included).

Nothing above is a claim that the feature works. The user's request was to land Q4_K_M
DFlash2 drafting; the checkpoint and local implementation exist, but switchboard wiring,
poly decode integration and production runtime validation remain unfinished.

## Integration constraints established by source inspection

The poly decode loop in `engine/src/poly/main.cpp` owns the speculative round:
`guesses.begin` → `engine.draft` → `engine.window` → target sampling →
`engine.keep` → policy update. Each accepted guess must be verified against the
actual target sampling history.

**Do not enable this path by setting `Engine::draft_`.** Although inline
`drafts()` reads that flag, `Engine::eval()` also uses it to select MTP output
buffers, and `Engine::keep()` invokes `draft_rows()` when it is set. These are
contracts of the native MTP block, not an independent DFlash2 switch. The target
has no such block and its buffers cannot be assumed present.

The upstream `--draft-model` option is also an MTP path: `Engine::load()`
passes it to `Shards`, and `load_shape()` rejects a checkpoint without
`blk.40.nextn.eh_proj.weight`. Calling the original `load()` unchanged with the
DFlash checkpoint therefore fails before any post-load hook. Any eventual
routing must distinguish formats before that call and preserve the MTP behavior.

The local proposal contract is `first_position == engine.pos()`, the anchor's
position. `block_rows` includes the anchor (2–8); the returned count is
`block_rows - 1`. Prefix taps end just before `first_position`. The diagnostic
`features/dflash2/taps/tests/integrated_test.cpp` demonstrates this convention.

`capture_eval_rows` and `capture_window_rows` wrap explicit engine calls; merely
installing their layer-tail hook does not capture ordinary prefill or decoding.
Production integration must connect normal prefill, single-token evaluation,
window verification and partial `keep`, and handle request resets, cached
prefix restoration, slot ownership, and graph replay. The current capture
adapter explicitly rejects graphs, split engines and halved windows. A valid
implementation must either support these modes or reject them before mutating
engine state; it must not silently lose taps.

The batched native-MTP path has another hard dependency beyond the gate:
`Engine::step()` writes guessed rows through `seq_state(seq, hn_)` even when
`draft_` is false (`engine.cpp:7675-7680`), while Sage has null `hn_`.
`seq_state` subtracts `state_` from that null pointer, so replacing only
`steps_guesses()` and `draft_many()` is undefined behavior. `--batch-mtp`
allocates `step_snap_` for recurrent state independently of `draft_`, but
does not allocate `hn_`; a safe adapter must resolve that write as well as
slot-specific taps and lifecycle before arming batch speculation.

The inline `guesses_at_once()` and `drafts()` also govern the scheduler in
`Session::generate()`. A block-at-once drafter masquerading as a token-at-a-time
MTP drafter skews the policy's cost accounting. An integration design must
address both the scheduler contract and `draft_`'s native state dependencies,
not just install a `draft()` seam.

The local forward and selector remain diagnostic, synchronous, and not yet
validated against an independent reference or the live target. No production
DFlash2 behavior is claimed.
