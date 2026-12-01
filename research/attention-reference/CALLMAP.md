# P1/P3 ABI and callmap at the pinned PolyStrata baseline

**Evidence level:** source/control-flow inspection plus local ELF symbol checks,
not a runtime hook-hit trace. Repository baseline `f9a45be`; unmodified upstream
gitlink and checkout `d62dfacbe185dfbb447e79c5fb1091ae189afc64`. On jykj,
`build-turbo/upstream/strata-poly` SHA-256
`4cfa949bdde78698a7287d36f7f7dbabc8b3bfe308ebbe7f455f15382929278b`
contains `herd_seams` and `herd_modules`, and all eleven Turbo targets below
are defined text symbols. Defined symbols also include Engine
`bind/eval/read/window/keep/step` (both overloads)`/keep_step/copy_seq/reset`,
`save_rows/load_rows`, and `Qwen35::gdn`. This does not establish that
trampolines patch or any particular workload calls those symbols. The prebuilt
file is evidence of resolution candidates, not a build receipt for new code.

All upstream file names below are relative to
`third_party/upstream/engine/src/poly/`. Line numbers refer to the pinned source.

## P1: one owner for fixed-width KV

`Engine::open(Options const&)` (`engine.cpp:2051`) has an existing outer
preflight precedent: Turbo's trampoline rejects non-Q8 CLI mode and non-
`qwen35moe` before opening, then verifies the concrete engine
(`features/turboquant-kv/src/seams.cpp:34–52`). CLI `--kv` is still
upstream's enum at `main.cpp:2161–2166`. Preserve it; identify the actual
experimental layout through the owner, not by reinterpreting a CLI enum with
two providers active. Resolve every requested symbol before installing hooks.
Reject Turbo and the new layout as a pair **before either patches**.
Do not use Dobby hook ordering as a provider interface.

| Turbo seam target | Static caller/role and obligation for a P1 owner |
| --- | --- |
| `Engine::open` | Admission before allocation: check model, HIP/geometry, layout, sequence mode and all disallowed options. |
| `Qwen35::alloc_caches` | `qwen35.cpp:187`; `engine.cpp:3872–3890` allocates base and batch slots; `take_bound` at 1605–1630 calls it again to bind old buffers, not necessarily to allocate. Preserve allocation order and native non-attention state. |
| `Qwen35::attn_store` | `qwen35.cpp:824–857`; project K/V, normalize and rotate K, then append with either scalar logical position or recorded device positions. Use the same owner and descriptor as the reader. |
| `Qwen35::attn`, `Qwen35::attn_block_pass`, `Qwen35::attn_rows` | `qwen35.cpp:1225,1269,1288`. `layer_head` at 1477–1494 branches by block pass, GDN versus Full Attention; ordinary attention can redirect to the rows path. `attn_rows` projects Q/K/V itself and gets per-sequence buffers/positions from `rows_of_`, `seq_buf`, and `at_`; it does not rely on an `attn_store` interception. Separate coverage needed for prefill, decode, block guesses, and batch/co-read. Preserve output gate and projection. |
| `Qwen35::card_row_bytes`, `Qwen35::save_card_rows`, `Qwen35::load_card_rows` | `qwen35.cpp:481,489,632`; the actual save order and load offsets must agree with the reported fixed width for every active Full Attention layer. `Engine::save_rows/load_rows` at 4259–4268 also advance by that width. |
| `Qwen35::load_extra`, `Qwen35::prefetch_layer` | `qwen35.cpp:630,1201`; upstream ring restaging is not a generic packed-layout reader. Turbo explicitly replaces both with resident-only no-ops (`seams.cpp:501–502`). P1 must prove native staging is unreachable or replace/reject it before allocating. |

Turbo registers precisely these eleven entries at `seams.cpp:539–557`.
The replacement `run_attn` calls its own `attn_store` C++ function and
directly dispatches its own `attn_rows` path (`seams.cpp:422–460`); a
trampoline hit counter on the upstream store alone therefore does not prove
stores were absent. Count at the owner as well as at outer boundaries.
Retain native RoPE as a separate contract. Existing YaRN replaces
`head_norm_rope` **and** `head_norm_rope_rows` (`features/yarn-rope/src/yarn.cpp:196–216`);
do not install a competing replacement to add capture.

## P3: capture, commit, archive

- **Capture domain:** both projection paths above run `lin_pair` into
  `kraw_` and `v_`. `kraw_` is not normalized; `k_` after
  `head_norm_rope` is already rotated. Capture normalized **pre-RoPE** K with
  an independently checked norm-only helper on the projection before reusable
  scratch is overwritten; capture original V and actual post-RoPE anchor K
  separately. Recover selected K rows at their absolute positions with exact
  configured RoPE once. Do not infer position from scratch-pointer arithmetic
  or from the capture batch index. A graph replay can reuse pointer addresses
  with different `at_`; no graph capture support by implication.
- **Commit boundary:** prompts go through `Engine::read` (layer-wise marks and
  co-reads, `engine.cpp:8280+`; caller `main.cpp:490`) and sometimes
  `eval` (`main.cpp:507`). An `eval` success advances position
  (`engine.cpp:8162+`). `window`/ `keep` (8767/8856) execute trial rows and
  accept a prefix, sometimes rerunning retained tokens after restoring a
  recurrent snapshot. `step` with guesses (7557+) builds per-slot positions;
  `keep_step` (7964+) accepts prefixes and restores rejected recurrent state.
  Capture records are tentative until the correct logical commit; rejected
  guesses neither become factor inputs nor consume refresh interval.
  `bind` switches slot state and `copy_seq` copies native buffers
  (`engine.cpp:1639–1673`), not a new sidecar. The owner must invalidate
  its sidecar generation on `reset` (`engine.cpp:4181`). Do not key the sidecar by Engine pointer alone.
  Inspect co-read, ordinary nonguessed step, bind, copy, reset and graph
  replay separately before widening the admitted profile.
- **Lagged publication:** initial bank uses the last prefill **anchor layer's**
  query, captured before Q scratch is reused. All Full Attention layers of
  a decode step use one bank plus that step's independently causal tail.
  Publish a validated next bank only after commit, then release old rows
  only after readers finish. A later layer's current Q is not available to
  an earlier layer. Save/rollback must restore ownership, bank and cursor,
  not merely copy recurrent float state.
- **Archive boundary:** `Conversations::Saved` and `save`
  (`conversations.hpp:225–254`) allocate fixed row chunks and emit exactly
  `m * row_bytes()` each; `read_start` (590–614) validates row/state
  widths and the **entire** length before changing engine state. Restore then
  resets/loads rows and state (268–295). Parking also assumes
  `(end-from) * row_bytes()` (748–763); rejecting external SAVE/LOAD alone
  does **not** secure in-process prefix/parking/pinning reuse. The outer
  session identity (`main.cpp:686–701`) binds version, model file sizes and
  edge bytes, CLI KV enum and row/state byte counts. It is not a full GGUF
  hash, tokenizer/RoPE/rank identity, and same-width formats can collide.
  Dense P1 needs explicit format compatibility and same-format round-trip
  proof. Do not append tags or variable Hachi factors after row payload.
  P3 needs a separate versioned, strictly validated archive or explicit
  token replay while unsupported cache operations are refused. These are
  templated conversation methods, not a proven interception point; an
  isolated runner or explicit product-level save/replay boundary is needed. Have shape,
  provenance and checksums validate before mutation, with named rejection
  of mismatches/truncated records and no changes on failed seal.

## First live acceptance, in order

1. **P0 trace:** on a private copy/process on jykj, pin source, ELF/toolchain
   and model/tokenizer hashes. Use real tokenizer prompts. Freeze runtime
   module list; run native Q8/FP32 and current Turbo + YaRN as **different**
   comparators. Record store/reader domains, sequence and logical ranges,
   hook hits and per-phase memory without logging user token contents.
   Existing DFlash2 tap wraps `eval/read/window/keep`
   (`features/dflash2/taps/src/callmap_trace.cpp:32–35`), but its runtime
   provider claims those same targets
   (`features/dflash2/startup/src/product_install.cpp:344–347`); never
   stack those hook owners.
2. **P1 first live scope:** resident, text-only, single-sequence,
   `--batch 0 --no-graphs --lookup 0 --no-draft`, no ring or DFlash2.
   Require named rejection of unproved operations, never native access
   to SAW-owned rows. Run zero-patch and module-off on the same graph/lookup
   settings (bitwise full-vocab logits and token outputs); then exercise
   dense SAW append→read on a real prefill plus decode; compare to the
   codec+FP32 attention oracle and native Q8 quality gates. Cover format
   refusal and any enabled fixed-width restore before adding graphs,
   speculation, actual BGEN/co-read, and long contexts. No production
   activation on symbol presence or a first-eight-token smoke.
3. **P3 first live scope:** after dense ownership works, keep one text
   sequence with graphs and speculation off. Validate actual pre-/post-RoPE
   capture numerically and its bounded host spool. Seal only committed
   prompt rows and exclude rejected generated candidates from tail updates.
   Use a synthetic-routing label until real Sage-specific scores exist. Audit K/V reconstruction, anchor selection, EB gather and dense
   attention before/after seal. Inject a failure before seal and confirm the
   old dense history stays usable. Verify unchanged old-bank reads until
   commit, memory peaks during factorization and actual bytes freed, then
   test independent archive round-trip or explicit replay/refusal. No
   verified production routing, GPU factorizer, capture or archive yet.
