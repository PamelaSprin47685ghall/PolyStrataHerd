# Bounded all-device merge contract, CPU witness only

The independent SAW state machine consumes one exact physical head and
query's canonical consecutive tile order. Each tile's decoded K/V plus
status remains tentative until all rows validate; a per-row tree dot and
local stable summary merge into persistent maximum/mass/weighted values.
Only a nonempty whole exact prefix may stage an output. On rejected
status, wrong layer/head, premature short tile, duplicate/gap, invalid
number, or wrong final count, no complete candidate is available. The
workspace bound per query is one decode tile, fixed channel-wide summary,
fixed per-row reduction workspace and one staged output. No
context-sized score or decoded workspace is needed. Layout/physical
identity is not inferred from these sums.

The runnable standalone C++ test borrows verified resident gate tile
views (not arbitrary packed pointers), compares both signed-key heads
against the existing CPU planner/independent value formula, and consumes
a lease-local prepared self row over the 2+1 tile boundary. A late
generation change falsifies the commit after the independent reduction
already completed. Ready arithmetic, a shape-correct device result, a
valid earlier tile and a correct nonterminal status cannot on their own
publish anything. Direct regression also injects duplicate/reordered,
wrong-head, oversized/early short tile, sticky failed-pack/fence and
nonfinite later-tile reports. Faults are logical CPU inputs, not device
error injection. No precision gate was tuned.

## Device implementation boundary

- The resident planner now exposes a geometry-only `visit_tiles` entry.
  CPU attention and the visitor use the same tile partition and slice code.
  The visitor admits committed rows or a currently valid prepared lease,
  clips at the exact query, and rechecks binding and lease after each
  callback. A stopped walk can have seen earlier descriptors; their
  presence never proves a later descriptor or authorizes publication.
  Capture the exact binding/lease/visible end and schedule only those
  canonical views on a verified stream. Do not let the device infer
  permission from a row pointer, successful load or score counter.
- One decoded tile slot per in-flight query and a distinct sticky status,
  verified next-row count and persistent summary. Queue decode, per-row
  score/value contraction, and ordered summary update on the same stream.
  Carry the tile identity and status as verified data; guard state update
  against partial/invalid rows. Do not recycle staging, status records,
  or query storage until their last event is drained.
- At exact endpoint, normalize into **separate** result backing. Verify the
  terminal stream receipt, complete next-row count, status, and unchanged
  binding/lease before handing this backing to the private consumer.
  If these cannot be proved, keep the old authoritative output and do not
  retry on unknown backing. A post-check stream failure involving a copy
  can partially overwrite a published raw pointer; use validated handle
  publication with distinct buffers rather than promising that an
  asynchronous final memcpy is physically atomic.
- No cap, current HIP artifact, active observer or serving integration
  changes follow from this host test. A future actual device stage needs
  its own standalone fault and ownership replay.

## Optional standalone HIP fixture

`native_saw_device_merge_witness.hip` is a separate fixture at this stage.
The archived three-row run collected at most two descriptors through the
checked resident planner with dummy CPU vectors (authorization only).
The current source uses the geometry-only admission visitor instead and
has a separate opt-in eight-row tile build. The actual G64 inverse,
Q8-V read, tree score, stable sum and normalization all run on the
explicit, uncaptured GPU stream. One tile slot is reused in stream order;
only half K and its decode statuses are materialized, no decoded V or
attention weights are stored across rows. There is one channel-wide
device summary and separate old/candidate output buffers. No native
model, engine join, cap increase or serving is included.

Before publishing a candidate handle the host fences successfully,
checks only the device terminal row/error receipt (not partial sums),
revalidates active device, unchanged epoch/arena/ownership and exactly
the same canonical views, then changes the local authoritative handle.
The device never takes the old buffer as a kernel destination. This
does not promise atomicity of a device copy to a previously published
pointer, because no such copy occurs. If completion cannot be proved,
the private process terminates without destructing borrowed buffers.

The idle-device test covers both physical heads with analytical
signed-K scores, committed prefix two, prepared prefix three and the
recommitted prefix three. A packed Q8 -128 in the last row leaves an
earlier valid tile but rejects publication. A late generation change
falsifies ownership after a successful device reduction. Both cases
must preserve the old buffer. Other layer receipts and source ranges in
this standalone fixture are synthetic bookkeeping, not claims about
native layer/producer data. A later model-backed implementation must
use verified device allocation/range/producer receipts for real views
and the pure admission traversal, rather than the archived fixture's dummy
CPU arithmetic. The archived three-row result is not an engine attachment.

### Eight-row tile boundary witness

The `HERD_SAW_DEVICE_WITNESS_TILE_ROWS=8` build was run once on the
guarded RX 6800 at 2026-11-30 22:07:11 UTC, starting with 110,931,968 B
VRAM in use. Exit 0, empty stderr and exact terminal stdout
`P1_SAW_ALL_DEVICE_MERGE_HIP_WITNESS PASS rows=9 tile=8 kv_heads=2`
were checked and archived. Witness SHA-256:
`026bd827bb9ebf8d0dd24fb7d57eeb368f269d09f340082a29f177a069545831`.
The archived two-row tile image was not replaced or rerun.

- Layer 39 uses query heads 7 and 15, which select physical KV heads 0
  and 1. The fixture populates the four packed planes at independent
  absolute addresses and requires an exact matching descriptor walk for
  [0,8) and [0,8)+[8,9). Signed K tags and scaled Q8 V use analytical
  host scores and values, not the device decoder, to check all 256
  channels. Eight rows must distinguish the paired boundary swap;
  the unchanged nine-row analytical result under that same swap is a
  negative check on the terminal-only criterion.
- Both heads pass at committed 8, prepared 9 and recommitted 9. A bad
  packed V on row 8 leaves a sticky rejection with next row still 8;
  a stale binding rejects an otherwise complete result. Both keep
  the original result backing unchanged. No original model is loaded.
- This witnesses the use of an eight-row full tile and a one-row tail,
  not q51's four-row tail, 52 native rows, actual packed contents or
  engine integration. Do not run the old typed bind again for those
  claims; follow the independently scoped model evidence design if and
  when that evidence is needed.

## Model-backed observer join, not yet qualified

For the next isolated cap-128 replay, keep the native route authoritative.
Bind each resident head to the exact K/V views after the original store and
before scratch reuse, with code/scale region identity and completed pack
provenance for both heads. A layer-level success flag copied from a separate
transaction is not evidence for a particular allocation or span. Capture
the q51 post-RoPE query for layer 39 on the owning stream while its row is
still valid, before reuse; do not infer that the scratch left after the
whole eval still holds that query. Pair it with committed q51 geometry
only after all ten layer captures and the accepted native endpoint.

Consume a detached unpublished result handle, never overwrite the live
attention/gate destination. Check a matched original replay's exact tokens,
actual configuration, path and complete logits independently of shadow score
error. Report binding/fence failure separately from numeric differences.
No context-cap lift, no resident replacement, and no native performance
claim follow from the existing synthetic checks.
