# Prepared SAW: launch budget before formal timing

This is a static count of the pinned private 16-query prepared witness,
not a measured latency or a decision to enable it. In each attention
layer, with radius equal to the admitted prefix and tile height eight,
let T = ceil(prefix / 8).

* Two physical groups each issue T decodes.
* For each of those physical tiles, the eight corresponding query
  heads currently issue eight individual merge launches: 16T total.
* The 16 output normalizations and one private stock gate add 17.

Thus the current **18T + 17** kernels per attention layer exclude
evidence copies, allocation, packing, synchronization, the native
path and projection. At the verified 52-row scope that is 143; at
512 resident rows it would be 1,169 per layer, or 11,690 if naively
applied to the ten attention layers for that token. At 8,192 rows it
would be 18,449 per layer. Running a full 512-token benchmark on this
diagnostic shape does not test the intended scalable implementation.

The packed arena stride is 816 B per layer/token (two physical heads
of 136 B K plus 272 B V) versus 1,088 B for equivalent native Q8 K/V:
25% lower *replacement* KV storage, not present observer VRAM
savings. The private witness still keeps both native and shadow
allocations. Neither this byte ratio nor the launch count alone
establishes speed.

The first distinct device micro for a lower-launch candidate should
cover both physical heads, all per-query reductions and a partial
tile, with the existing independent same-packed reference and an
invalid late row in the same setup. Start by putting each physical
tile's eight merges in one grid (no change to math or partitions);
evaluate further multi-tile fusion only with bounded storage and
unchanged final-status/epoch semantics. Check the actual resulting
launch count and correctness in the same micro before a production-like
timing arm, not by simply raising the fixed witness cap. No run was
needed to establish these counts.

## First grouped path implementation (compile evidence only)

The new off-by-default `HERD_SAW_Q51_GROUPED_MERGE` private
receiver path replaces eight separate per-physical-tile merges with
one exact eight-block grid. Block `i` uses its own Q, summary and
block-local shared reduction; the decoded K tile and flags are read-only
across all eight blocks and are not overwritten until that stream
dependency retires. Both kernels call the same row/tile merge body.
The archived images, support, original gate and defined endpoints have
not been changed. This is no timing claim.

The compiled grouped path has two launches per physical tile (existing
decoder plus grouped merge), or **4T + 17** with the sixteen terminal
normalizers and one gate. Example launch counts per layer are 45 vs 143
at q51, 273 vs 1,169 at a 512-row prefix, and 4,113 vs 18,449 at 8,192
rows. These counts exclude current observations, host and data costs as
before; even grouped launch cost still grows with T.

`native_saw_grouped_merge_witness.hip` is a separate synthetic
combination shape, not a replay of the earlier two-row-head fixture.
On one future guarded invocation it would run an 8+4 extent with both
physical groups, sixteen distinct Q amplitudes and all 4096 output
channels checked against the independent Walsh-sign score formula.
In the second arm a late -128 V code affects only the high eight query
heads; the other eight can still finish but the complete candidate row
must not publish. The exact same stream and allocations can be reused
after the first arm retires. It expects 24 decode/merge/normalize
launches per arm without a real engine gate or projection. Both the
grouped receiver and witness were compiled, neither was executed.

The standalone grouped fixture has now been linked against only the
independently pinned real G64 decoder object and HIP runtime. Private
image SHA-256
`3835f3897cc4abb8a01121bbd809a8b5d7f17019a5379b08e7acee3004fb6b25`.
Static x86-64 PIE, grouped symbol, original decoder, expected two-arm
terminal marker and absence of singleton merge / engine / Dobby
entries all verified. No ELF execution, HIP initialization or GPU use
was part of this qualification. This bounded no-model image is ready
for one future admitted invocation (a short operational timeout is a
guard, not a performance estimate). Both arms share scratch only
after the exact one stream retires; launch/exception unwind drains
before freeing any device allocation, and a failed retirement instead
terminates. No old control, q51 case or prior synthetic fixture is
needed for this distinct question.

### Observed grouped micro

Exactly one no-model invocation qualified on PCI 0000:07:00.0 at
2026-12-01 00:20:54.751277 UTC with 102,027,264 B prelaunch VRAM in
use. The private lock was held through direct child wait, using the
verified executable FD. Actual child and wrapper exited 0; empty
stderr and exact two-arm `SAW_GROUPED_Q8_COMBINATION_PASS rows=12
heads=16 kv=2 launches_per_arm=24 arms=2` were verified. The
12-entry terminal manifest SHA-256 is
`5abb49f95c0c1817036f2193875f1b82783fb68f4a10181ab078306e93cc71a5`.
All full-row comparisons passed on the 8+4 two-physical-head path;
bad late KV1 left all eight KV0-query summaries valid but rejected
the complete candidate. This is not real-model replacement or
performance evidence.

The next structurally distinct cost gate can batch up to a fixed B
consecutive logical tiles per physical group. Decode their contiguous
packed K in one grid into bounded scratch (for B=8, 64 rows means
32 KiB half-K plus 64 statuses); then each of eight query blocks in
the grouped merge visits its already-decoded tiles in order using
the same per-tile frontier and sticky error check. No on-device
cross-block barrier is required; only the ordered same-stream
decode→merge edge crosses kernels. Split at noncontiguous physical
allocations/page boundaries and revalidate the absolute geometry and
lease before/after. This would reduce launch count to 4ceil(T/B)+17
for contiguous groups with no context-sized scratch. Wait for
materially changed device code before any further synthetic run.

### Bounded eight-tile batch (compiled, not executed)

`native_saw_bounded_batch` streams the existing canonical authorized
eight-row tiles through one assembler. It holds at most one aggregate
for a physical group (no allocation growing with context). It joins
only the next exact logical row with matching plane strides, physical
allocation identities and contiguous per-plane starts; a true page
gap or fixed eight-tile capacity ends the aggregate. It refuses
bad extents and rechecks the exact layer capability immediately
before and after every flush. A callback cancellation cannot submit
the next batch. The mapper/caller must still establish actual
allocation custody; logical geometry does not authenticate pointers,
and any partial enqueue must be safely drained.

The new HIP path retains at most 32 KiB decoded F16 K and 64 status
entries. It performs one existing G64 decode and one eight-Q-block
merge per physical aggregate. In that latter launch each block visits
its own logical tiles in row order and uses the existing per-tile
frontier and sticky error check, with only block-local barriers.
The scratch stays read-only until all eight Q consumers retire
before the next same-stream decode. Devices never publish from this
launcher; all-head endpoint/state and lifetime remain the caller's
responsibility. Existing one-tile objects and witness are untouched.
The focused host case checks a 100-row traversal: KV0 batches 64+36;
a KV1 physical gap after row 71 gives 64+8+28; short allocation fails
before consumption, and stale lease after one flush stops the walk.

Next distinctive device micro, only after eventual authorization:
use that 100-row shape and separate true physical page extents.
Write a different signed K/tagged V per layer/gathered row/head and
use all 16 distinct Q; reserve the known final query plus its proper
layer capability. Import both mapped physical regions, preserve
their absolute row identities, and retain one finite detached
all-head output and per-head counted next/error. Reference uses the
existing packed oracle's independent `_decode_key`, `_decode_value`
and stable host contraction over 100 row-ordered bytes (not either
GPU mapper's relocated pointer arithmetic). The four final rows
exercise partial K/V decode after a physical gap. In a second arm
reuse the exact scratch only after drain and place a late -128 V
at KV1 row 99; KV0 reaches 100 while KV1 must retain next=96 and
fail whole-row publication. Fixed five physical aggregates means
10 decode/merge +16 normalization launches =26 per arm, no native
gate or model. One such two-arm run is enough to resolve cross-batch
semantics; it does not need the prior 8+4 witness or a model replay.

**Why the submitted aggregate cannot cross a physical hole.** For each
of the four planes, the first canonical tile was proven to lie in one
particular bounded allocation. Extending its aggregate by a tile
requires the exact next logical index, the same allocation base and
extent, unchanged row width/stride, and identical physical start to
`aggregate_origin + aggregate_rows*stride`. Therefore inductively
every appended row address matches the single affine progression in
the same allocation. A different allocation always ends the
aggregate, even if its virtual start happens to follow the previous
bytes numerically; a physical start discontinuity within an allocation
also ends it. Checked arithmetic rejects wrap and the device launcher
checks the aggregate's complete last-row extent anew. As with the
native Q8 format, unused interleaved bytes inside one row stride are
not read; that prescribed pitch is not an allocation hole. A tile
itself that spans two pages is rejected by the mapper, not silently
bridged, and a current lease check runs on both sides of every
submitted batch.

The new standalone fixture constructs three actual separately allocated
synthetic device pages, queries their allocation extents, and explicitly
checks nonadjacency across KV1's row-72 boundary. A single valid
synthetic layer lease yields KV0=64+36 and KV1=64+8+28, and must still
be live after drain. Both validity arms share only retired buffers and
mint different leases. The independent direct Walsh score comparator
checks all 4,096 outputs, with distinct tagged scores and poison in
unused interleaving lanes. A damaged KV1 row 99 leaves its eight heads
at next=96, while KV0 reaches 100; the staging decision nevertheless
keeps the original full row. The bounded terminal marker for one future
admitted invocation is `SAW_BOUNDED_BATCH_DEVICE_PASS rows=100 heads=16
kv=2 batches=5 launches_per_arm=26 arms=2`. No new GPU execution is
part of the compile/link qualification.

### Observed bounded-batch micro

Exactly one 100-row no-model invocation ran at 2026-12-01
00:26:30.791932 UTC on PCI 0000:07:00.0, prelaunch VRAM 102,027,264 B.
The private GPU lock and exact executable FD
`c59d20c30cc4873181ac51dd9518036d81936978070d8ffa1d089d225cb5bcbd`
were held through direct wait; actual child and wrapper both exited 0
and stderr was empty. All 13 entries of the terminal manifest
verified, SHA-256
`c1cc401c18e9e126448a5f45350f2a019eb0983c6d7748931d18c63e13c251b4`.

The exact single terminal marker confirmed 100 rows, Q16/KV2, five
physical aggregates, 26 decode/merge/normalize launches per arm
and both healthy/late-fault arms. The healthy stage compared all
4,096 coordinates against the independent synthetic oracle. A bad
KV1 row 99 left KV1 query summaries sticky at next 96 while KV0
finished 100; the complete row was not published. This is not a
timing, live projection, scale or formal quality claim. No model
or earlier fixture was run with it.

## q128 all-layer V2: decision before formal timing

The accepted V2 receipt establishes bounded correctness, not speed. At the
pinned native singleton the route is `Qwen35::attn -> attend`: no row map,
ring, graph recording, or fdec. In `kernels.cu::attend`, Q16/KV2/D256
takes `attn_score_reg_kernel<8,2,true>`, then one softmax and
one value kernel (closed environment disables optional HIP split paths).
At one row there is one chunk; the stock sigmoid gate is a fourth
launch. The native output projection and native K/V stores are shared
work, not a candidate gain.

For contiguous P-row prefixes the checked B=8 path has two physical
groups, each with ceil(P/64) aggregates. Each aggregate launches one
G64 decode and one grouped merge. The launcher still emits **16 separate
normalizers**, then the projection adapter adds one detached sigmoid.

| Prefix | Stock attention + gate | B=8 private read + gate | Both retained by V2 |
|---:|---:|---:|---:|
| 129 | 4 | 29 | 33 |
| 639 or 640 | 4 | 57 | 61 |

These are kernel launch counts, not timings; they exclude memset,
copies, packing and native projection. V2 additionally retains the
native stores and writes a separate shadow format; its shadow encode
itself adds four kernel launches (finite V validation, two G64 K
encodes, one native Q8 V store). Each attention layer also explicitly
synchronizes the owner stream at least seven times on the success path:
four shadow publication checks, one after the B=8 reader, one after
the private gate/evidence, and a distinct one after the native
projection. Blocking flag/data copies are additional. V2 reads back
4096 pre-gate values, 16 summaries, and exact Q/packed/gate evidence,
then sends the host pre-gate row back to the device for the private
gate. All ten layers repeat this work. The stock gate runs before the
private wrapper, so the entire stock attention+gate sequence is a
strict same-stream predecessor even when the candidate is selected.
No savings from the packed read can remove that predecessor in this
image. This is a structural reason not to benchmark V2 as a speed
candidate, not a quantitative lower bound comparing different kernels
on real hardware.

**Next useful gate, not another model run.** Build one model-free warm
matched benchmark only after a real replacement path bypasses stock
contraction/gate on the admitted candidate and has device-resident
row validity/selection, a grouped normalizer, no host evidence copies
in the measured loop, and no per-layer host fence that is required
merely to inspect evidence. Keep the causal owner-stream retirement
and pre-projection fallback proof; do not silently eliminate them
from the candidate. Priority is removal of duplicate stock and
host round-trips before tuning B, followed by combining physical
decode+query work where beneficial; grouping normalizers alone still
leaves 14 and 42 private launches (read+gate) at the two prefixes.

One eventual process on the same guarded GPU can answer the speed
question at 129 and 640: warm each arm, then alternate the measurement
order in matched batches on one owner stream. For each prefix, use
the same synthetic source K/V and eight distinct queries per physical
group, same position, 16×256 output and exactly one native sigmoid.
Pack each matched source in its own actual storage format before
timing. Call the original stock `attend` path with the precise
no-ring, no-graph, no-fdec Q8 signature and capacity-dependent scratch.
Compare the proposed resident packed path, including its real
selection/fallback readiness cost and native gate, with no stock
contraction on the successful candidate arm. Run outside timing
checks of every output using the respective independent same-packed
reference and a finite full row. Do not conflate a difference due
to quantization with an implementation error. Both arms also
report stream-event time and host submit-to-retire wall time, using
reused allocations and separate retained outputs under identical
custody. Use a small ring of fixed resident source rows prepared once
for both arms, report warm locality and both orders, and avoid
sampling a single output cache location. If relevant to the planned
product route, time an additional same-process paired accounting
section including one equivalent new-token append, using the native
store in stock versus only the intended replacement store in the
candidate. Nothing allocated, copied, or checked only in the real
candidate may be moved outside the compared section and still be
claimed as whole-route speed. A pure read win with an append/selection
loss does not justify a formal 512-token run. An observed win is scoped
to this warm model-free micro, never a model throughput claim.

### Exact point before ordinary singleton stock attention

The pinned X86-64 Qwen35 object (SHA-256
`46ffa009dc60c57ff9c6d9a1a75e699eddfd98137c0436d3166d04fe80adad02`)
has one ordinary post-store Q8 singleton call to `strata::poly::attend`
at object offset 0xa928, with external PLT32 relocation at 0xa929
against
`_ZN6strata4poly6attendEPKfPKtS4_liPfiS5_iiifPviibPKximNS0_4Kvq8ES9_S2_mS5_`.
It returns at `attn+0x9ad`, jumps into the common native sigmoid
and then the original `Engine::lin`. The independently linked final
q128 image locates the call at 0x1215ae8. This call boundary, unlike
the previous `Engine::lin` wrap, permits a true choice between
attention implementations without patching upstream or duplicating
the original attention body. A separate exact private image can
wrap this relocation while leaving gate/projection unwrapped.

A wrap is process-wide, so unknown call sites must forward every
argument untouched. Arm only inside the existing owner-thread native
attention scope, after the current layer's exact original store and
before any stock contraction. Gate on the pinned ordinary call
site (ASLR-relative return PC only in that exact ELF), block and
layer, singleton position, exact current layer capability/lease,
stream and device, Q/output/score pointers, dimension tuple and
scale, null F16 cache/at/sinks/ml_out, zero window/ring/room,
false whole, and both actual block-bound Q8 cache descriptors
including pitch. Keep native and candidate buffer coverage checked
before any launch. The safe state machine is:

* Unarmed or preadmission known reject, with stock backing ready:
  execute original `attend` once. Neither the live destination
  nor current projection has been touched by candidate work.
* Preadmission accepts: choose packed exactly once; no original
  `attend` in this branch. Only expose a complete finite 16-head
  result to native `att_`, then return to the unmodified native
  gate and projection.
* After committing the packed route, any launch/partial-row/lease
  or unknown retirement failure is terminal before returning to
  the native gate. Never rerun stock even when it appears safe to
  reuse the destination; an unknown stream drain retains backing.
  A rejected later layer is on the current model trajectory, not
  a reset of already selected earlier layers.

Current diagnostic B=8 code could prove this control edge after
a bounded rewrite, but is not a near-four-launch implementation.
The existing detached reader normalizes sixteen times, synchronizes
to publish host results, and does not provide a resident direct
pre-gate row. To keep the native gate unchanged, it cannot consume a
potentially invalid row speculatively: either check one compact
all-head device-completion receipt before returning from the wrapper,
or prove readiness was completely established by prior ownership
and production checks (still treat submission faults as terminal;
do not assume an as-yet unfinished output is valid). For an initial
CPU/link adapter or matched micro, carry the first version's compact
retirement cost honestly; one stream event is not a license to
eliminate the semantic barrier. A fully device-conditional terminal
would need to guard the downstream native gate/projection as well,
outside the present unchanged-native scope.

The near-four-launch target is instead two packed kernels plus
the unchanged native gate (and, if indispensable, one bounded
device publish operation): (1) one grid across both physical
groups and causal row partitions, decoding K locally once per
partition and contracting the eight query heads against matching
V into indexed max/mass/numerator summaries; (2) one deterministic
ordered join/normalize grid for all 16 heads, with sticky invalid,
exact frontier counts and finite checks before publishing eligibility.
Disjoint partitions fit in bounded capacity-640 scratch and do not
need cross-block barriers; each uses the existing decoder's F16
rounding semantics, so do not substitute a purely algebraic
Walsh-space dot that silently changes the rounded keys. Per-group
failure must block the entire row. Distinct exact outputs and
one invalid final partition test the publish rule before timing.
A device-to-device publish, compact status transfer and wait are
real costs even when not counted as kernels. This is a proposed
implementation, not a kernel latency result.

Keeping the actual original Q8 cache is required for ordinary
mid-run stock fallback. In this private first route native stores
and shadow packing still both run; the bypass can save duplicate
attention but cannot claim 25% live storage reduction. Dropping
native backing would require a distinct ownership/storage policy
and fallback contract; the lossy G64 constants cannot restore
precise original Q8 K codes. Existing verified artifacts remain
untouched; this section is static, no additional GPU or model.

The isolated q128 pre-work image has now compiled and linked against
the pinned 2-grid provider (object SHA-256
`6e218adcb66648f2603e37470c69a8ddd0e2805134ca87304a87fff9e3f86580`).
Artifact `saw-nearfour-q128-link.SHGKot/candidate-q128-prework`
SHA-256 `4a5f9970956e87a8d579b2501afcb3e013dd1b2ceb0d26feff43971e49e77754`,
manifest `ddd82753a76d2fa606a0129212e165cbe7678618e6a6fac1d7e090fd71f9253a`.
The fresh native base is 0x1213f00, ordinary packed call 0x12148a8
and return 0x12148ad; the direct rel32 destination is the new
wrapper at 0x1151e00, not an old-image address. The actual binary's
CPU-only preflight validates this displacement before hook
installation; linked stock sigmoid and Engine::lin remain unchanged.
A bound detached row is transferred device-to-device into original
att_ only after the provider's healthy 16-head retirement, and
that exact transfer also retires before the untouched stock gate.
The adapter counts only exact stock/packed decisions and reports
the accepted ten-layer mask after the native endpoint, not
pre-admission attempts or unverified numeric rows. This image has
not run on GPU or opened a model. It is not itself a benchmark or
a standalone numerical oracle.
