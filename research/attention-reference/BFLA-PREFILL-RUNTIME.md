# BFLA-v2 private prefill integration plan

Scope: pinned PolyStrata `d62dfacbe185dfbb447e79c5fb1091ae189afc64`,
Sage qwen35moe, gfx1030. This is a proposed stand-alone replay path plus
a CPU causal probe. No kernel or hook has been connected, and neither CPU
reference confers fidelity to the paper's released device implementation.
The [BFLA source notes](../../features/bfla-v2/REFERENCE-SOURCES.md)
document that the released configurations do not cover Sage D256/GQA-8
on gfx1030.

## Exact hook and ownership

Use a new opt-in private HIP replay target, with the file-backed IDs and
effective-options receipts from the isolated native Q8 long driver. Keep
the published 128-row SAW experiment as-is. First target 8,160 prompt +
32 forced IDs at cap 8,192; never raise a row cap to admit this path.
No server, graph capture, batch slots, speculative windows, images, ring,
reset/restore/reuse, multi-card, mixed modules, or alternate attention
dispatch. Require pinned expert count/fingerprint, exact Sage geometry
(10 full-attention layers 3, 7, ..., 39; D256, 16 Q heads, 2 KV heads)
and native Q8 K/V. Use the same resident allocation, runtime environment,
attention flags, teacher-forced IDs and eval schedule for both arms.
Do not inherit the native 8K profile without post-load validation.

The pinned call chain is `Engine::eval` → `run` → `Engine::layer` →
`Qwen35::layer_head` → `Qwen35::attn` (unrecorded, full-attention,
one sequence). See upstream `engine.cpp` at `Engine::eval` /
`Engine::layer`, and `qwen35.cpp` at `layer_head`, `attn` and
`attn_store`. The P1 trace obtains the concrete signatures in
`features/kv-runtime/p1-trace/trace.cpp`:

- `Qwen35::attn(Block&, int layer, int64_t pos, int n)` is the logical
  private reader seam. It alone still sees layer identity and Q RoPE,
  native store assembly, gate and output projection. Do not intercept
  the generic `attend_batch` GPU launch globally.
- `Qwen35::attn_store(Block&, int64_t pos, int n)` projects K/V,
  normalizes/rotates K, and writes Q8 codes and scales. With a store hook
  active, use one original-store trampoline call, not a recursive hook
  or a second call after running the original full attention. Resolve all
  required symbols before patching; do not install P1 or Turbo alongside.
- Native remains the sole KV storage owner. BFLA owns a separate,
  disposable index and, only in the experimental path, the selected
  prefill read. Do not drop or relocate any Q8 rows that sparse prefill
  omitted. Original one-token decode must see the entire native history.
  Untouched decode code does not imply identical logits between a dense
  and genuinely sparse prefill, since those prefills change activations.

An earlier/later test block with `n >= kStageRows` is not a reliable
phase flag. The new driver installs a scope-local explicit Prompt or
Forced phase with engine identity, prompt last absolute position and
expected `(pos, n)`. The separate final prompt singleton still counts
as Prompt, regardless of routing policy. Admission to the private reader
requires a matching active scope; fail closed on a mismatched engine, bad
span, unexpected layer, ring, recorded entry or alternate path. Validate
once per layer and advance phase
only from the audited driver; hooks must not infer total prompt length
from one chunk. For the first version route forced phase and declared
protected tail to original native **before** experimental writes.
A chunk straddling the protected boundary deliberately uses the original
path for the entire chunk and records why; this conservative boundary is
independent of later output. A wholly protected stream is not coverage
of the sparse path.

## Stage contracts

1. **Index.** After the original store on the same stream, capture its
   current FP32 post-RoPE K from `k_` (not `kraw_`, Q8-dequant K, or
   pre-RoPE captures); Q is captured from `q_`, not interleaved gate
   scratch `qg_`. Use the pinned head counts for each tensor, headwise
   RMS then average, adjacent feature reduction, second RMS, normalized
   WHT, block mean, and the reference E4M3FN per-block scale. A concrete
   initial private geometry is B=128 tokens and feature width 32. Keep a
   per-layer running sum/count for the open block; never merge rounded
   pools or prefill-wide means. A later tile ranks only completed strictly
   historical optional blocks. Partial/current blocks are admitted
   explicitly and carry occupancy bounds, never indexing padding.
2. **Support.** Convert the logical absolute query endpoints (and
   eight Q-head positions per KV group if packed) to block IDs.
   Each Q head maps to KV head `q_head / 8`; a shared compact token
   feature need not duplicate stored index data. Apply fixed sink/local/
   current mandatory support; use rational token-unit Ratio-K before
   ceiling to blocks. Predeclare the effective quota and tie policy.
   Protect the suffix using full prompt length and the separate reference
   packed tile geometry, not current eval size. Infeasible quota or
   missing coverage yields rejection, not a hidden wider support.
3. **Read.** A bounded correctness-first device kernel should walk sorted
   selected absolute blocks, reconstruct original Q8 K/V for the correct
   head, apply logit scaling and **per-query** `key_pos <= query_pos`,
   and online stable softmax with FP32 accumulators. Merge splits with
   their local maxima and sum masses; reject empty support and invalid
   positions. Write original Q head order into `att_`; retain native
   `mul_sigmoid` and `lin(B.wo, ...)`. The full-support control must use
   identical decoded backing and the same causal interval and scale; do
   not compare a separately compressed V or require identical FP16/GEMM
   and kernel arithmetic. Finite local numeric comparison is separate
   from structural coverage and does not stop implementation.

**Selection itself needs a causal contract.** Masking Stage 3 does not
prevent later *queries* from changing an earlier query's support via
Stage 2 tile-wide ranking; a later key in an open block likewise must not
influence optional ranking for an earlier query. The initial private
scheduler must use one logical query token per selection unit
(eight repeated packed lanes per KV group if needed), or explicitly
prefix-only tile descriptors. This is a causal adaptation, not an
assertion of output parity with the paper's shared-tile selector.
Share execution work only once prefix invariance is demonstrated.
A shared-tile ablation that fails split/prefix invariance must be
labeled separately and cannot masquerade as this opaque causal cache
reader. The supplied test exhibits a future-query support dependency
even while future-value masking is working.

## Lifetime and first implementation slice

Pin a sequence generation, a fixed device and the original compute
stream before allocations. Stage 1/2/3 run in order on that stream.
Device scratch must stay valid through Stage 3 and through any witness
copy; do not lend engine work buffers across layers. Advance staged
layer frontiers only after their writes and selected reader validate.
Accept the shared step only after the outer eval advances the exact
position and fences as necessary (prefill without logits does not imply
a final stream wait). Error after native mutation makes this one-shot
experiment unusable: discard/poison sidecars and exit without retry,
fallback, incomplete receipt promotion or native rollback claims.
Release scratch after its last fence. Future support for speculative
rollback, graph, and restoration must prove real lifetimes or rebuild
the index from validated native rows with separately specified domains.

Storage example, not a device resource claim: at cap 8,192, ten layers,
128 rows/block and a single 32-byte E4M3 feature plus 4-byte scale per
block, the raw committed index payload is 23,040 bytes. At cap 524,288
the same arithmetic gives 1,474,560 bytes, not a supported cap. Count
metadata, open sums, device alignment and scratch separately. Bound
query features by one eval chunk, select/score in slabs and retain only
selected optional scores/top-k bounds; do not allocate a full
prompt-by-block or prompt-by-vocabulary matrix on device. Keep the dense
coverage control slab-based too.

1. **Executable next:** add a private single-engine shadow observer from
   the aforementioned store seam. Call the original Q8 store exactly once
   and capture/fence bounded post-RoPE samples, emitting actual
   `layer,pos,count,phase,expert_set` plus Stage1 completed-block counts.
   The original reader drives outputs in this observer. Compare one-shot
   and differently split appends at an identical block boundary against
   the CPU equation reference; shadow receipts are not a sparse claim.
2. Add explicit full-support replacement at the `attn` reader seam using
   the original K/V store and Stage 3. Validate differential pre-gate
   tensors and observable exact coverage (all ten layers, order, no
   duplicate store, no alternate dispatch) on fixed-input controls;
   after the protected/chunk policy, require observed nonzero prefill
   route count and zero replacement calls in forced decode. Bring up
   short isolated probe first, then 8K. Label the exact binary and
   observed positions. Keep producer/native compile/runtime pin equal.
3. Enable support-based prefill only after independent per-stage
   validation. Compare retained mass and top-1/KL against the separately
   pinned dense arm; report misses honestly without blocking unrelated
   architecture/lifecycle development. Require a stress case with two
   optional blocks, a future-query/value perturbation and a protected
   tail straddle. Measure performance on this real sparse route before
   asserting speedup; neither shadow nor dense full-support counts.

Standalone CPU fixture (no engine or GPU):

```sh
c++ -std=c++17 -O2 -DNDEBUG -Wall -Wextra -Werror -pedantic \
  -Ifeatures/bfla-v2/include features/bfla-v2/tests/runtime_prefill_oracle_test.cpp \
  features/bfla-v2/src/reference.cpp -o /tmp/herd-bfla-runtime-prefill-oracle
/tmp/herd-bfla-runtime-prefill-oracle
```

It checks support dependence, an independent dense denominator, retained
mass, tail index, and absolute packed position mapping. It cannot
validate device ordering, allocation, source-paper parity or live routing.

## Offline 8K paired witness

The engineering validator consumes two distinct offline directories, each
with `stdout`, `stderr` and `logits.bin`, the two exact token files and
their independently pinned raw SHA-256, and observed process exit codes
from the producer (both must be zero).

```sh
python3 research/attention-reference/bfla_stage1_pair.py \
  --native-dir NATIVE_DIR --stage1-dir SHADOW_DIR \
  --prompt PROMPT_CSV --forced FORCED_CSV \
  --prompt-sha256 PROMPT_PIN --forced-sha256 FORCED_PIN \
  --experts 9200 --native-exit 0 --stage1-exit 0
```

It checks canonical token artifacts and their independently computed
unsigned LE32 hashes, matched expert FNV, 97 absolute evals (64 prompt
batches and 33 singletons), 970 ordered shadow-layer markers, exactly
63 completed blocks per layer by prompt completion (forced remains
63), and exact raw equality and SHA-256 of both 33×248320 finite LE
binary32 blobs. Native's typed effective-profile receipt is enforced
only for the fields its image emits; the source additionally checks
settings not printed in that receipt. Expert FNV is an observation,
not a cryptographic expert inventory. The validator does not establish
trusted producer identity or discover process exit codes itself.

The original Stage 1 replay emits only the raw input digests and has no
separate reported effective-options record. It remains unsupported in
default strict mode. `--allow-legacy-stage1` enables a finite exact
comparison, but an equal result is `legacy-diagnostic` (exit 3) and
lists these two missing attestations. A strict future producer appends
`prompt_ids_le32_sha256=HEX forced_ids_le32_sha256=HEX` to the existing
input line after `experts=N`, and emits one
`BFLA_STAGE1_READY {"context":8192,"max_rows":128,"batch":0,"graphs":false,"draft":false,"window":1,"kv_format":"q8_0","kv_grow":false,"kv_resident":0,"vocab":248320,"experts":N}`
on stdout before DONE; values must be measured or checked post-load,
not echo a request. No status counts as a formal quality pass, sparse
Stage 2/3 claim, or performance witness.

For the original root replay wrapper with mixed stdout/stderr, preserve
its unsplit `native.log` and `observer.log`, `native.f32` and
`observer.f32` arrays, and wrapper `exit.txt`. The separate
`bfla_stage1_combined.py` adapter accepts that legacy layout:

```sh
python3 research/attention-reference/bfla_stage1_combined.py \
  --run-dir ORIGINAL_ROOT_DIR --prompt PROMPT_CSV --forced FORCED_CSV \
  --prompt-sha256 PROMPT_PIN --forced-sha256 FORCED_PIN --experts 9200 \
  --expected-fnv OBSERVED_PINNED_FNV --confirm-set-e-chain
```

Use the confirmation flag only for the known sequential, fail-closed
`set -e` wrapper. The tool hashes exact raw logs, checks combined
chronology without assigning stream provenance, and requires both
completion records and the exact wrapper `0\n` status. Equal blobs
yield `legacy-combined-diagnostic` (exit 3), not a strict pair pass.
The report never invents separately observed child exits or stdout/
stderr provenance.
