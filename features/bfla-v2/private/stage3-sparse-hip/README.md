# Private synthetic Stage3 sparse HIP witness

This standalone, excluded-from-ALL target forks the existing full synthetic
reference's Q8 decode, 16×256 GQA/reduction and fenced publication without
changing the existing reference. It is not wired to a live engine or CTest.
No production enablement, native sparse route, device-fit or speed claim.

The synthetic harness obtains occupancy from the actual Stage2 selector,
using a synthetic completed-history prefix, and checks it independently with
the CPU diagnostic. The HIP adapter validates Stage2 quota and mandatory
interval geometry on the host. Each CTA then checks all device spans before
reading any selected row: strictly ascending IDs, canonical start and clipped
end, no block above current, and both mandatory integer intervals covered.
The counters can only advance on their exact next ID, so they cannot skip
missing mandatory blocks, even when replaced with an otherwise valid
optional block at the same quota. The adapter does not attest ranking,
historical provenance, actual allocation extents, or native fit. Caller
must keep immutable input ranges and metadata live until return.

The causal horizon is q+1 even if backing is ready further. At q=514 a
poison in a currently omitted but causal row must remain invisible to the
retained reduction, yet reject if that entire optional block is selected;
a future poison must remain invisible even to the full CPU oracle and
reject when admitted at q=515. Separate malformed cases substitute valid
optional blocks for sink, local, and current; duplicate, reorder, and
future-containing span are rejected. All 16 heads are compared against
independent CPU retained means, with distinguishable KV group signs and
nonzero/distinct queries. A later-head error or bad status must leave the
full output sentinel unchanged. HIP API failures are not rollback.
Scratch equals the old reference: 4096 tentative floats, a single flag,
and 256 shared doubles per CTA, excluding caller inputs and metadata.

Separate build and CPU-only validation (no HIP API calls by the CPU mode):

```sh
cmake -S features/bfla-v2/private/stage3-sparse-hip -B /tmp/bfla-sparse-hip \
  -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_COMPILER=/opt/rocm/core-10.2/lib/llvm/bin/clang++ \
  -DCMAKE_HIP_ARCHITECTURES=gfx1030 -DCMAKE_PREFIX_PATH=/opt/rocm/core-10.2 \
  -DCMAKE_HIP_FLAGS='-Wall -Wextra -Werror'
cmake --build /tmp/bfla-sparse-hip --target herd-bfla-stage3-sparse-q8-hip-witness -j1
/tmp/bfla-sparse-hip/herd-bfla-stage3-sparse-q8-hip-witness --cpu-only
```

A later explicitly scheduled synthetic run uses `--synthetic-device`
and must see exit 0 plus `BFLA_STAGE3_SPARSE_SYNTHETIC_PASS` (exit 77 is
no device, not pass). Compile success does not attest the device tests.

## Fixed 128-row staged architecture micro

The existing per-head reader and fenced publication are reused with a second
grid dimension for queries 384..511. Two KV heads, four physical Q8 planes,
D256 and 16 query heads follow the admitted layout. This is a synthetic
reader, not the native tuned dense backend. The all-support and fixed
missing [128,256) routes use identical resident buffers. The last span is
clipped at each query, not the end of the tile. No rank or mask is retuned.

| Evidence | All support | Missing block | Avoided |
| --- | ---: | ---: | ---: |
| Causal query × KV-row visits independent of heads | 57,408 | 41,024 | 16,384 |
| Distinct referenced K/V rows across the tile | 512 | 384 | 128 |
| Distinct referenced K/V code+scale bytes | 557,056 | 417,792 | 139,264 |

These counts are compile-time checked. A later separately authorized
device run first checks real per-CTA visit counters (incremented within
the K/V loop) across all queries and heads and compares every output
against an independent analytic mean. The nonzero-Q,
constant-key-per-KV-group fixture makes all-support exactly dense; it
does not prove native rounding parity for arbitrary scores. Logical
code and scale load expressions each lose 134,217,728 instances, not
measured DRAM transactions or allocated bytes.

Only after structural checks does --tile-synthetic-device take one
diagnostic wall-clock sample per route with counters compiled out.
Samples include membership construction/upload, reader, both fences,
status and full-tile publication. This is not a speed threshold or
a comparison against the optimized native dense backend.
--tile-cpu-only only reports the footprint and makes no HIP calls.

## Compile-only grouped K/V reader candidate

The old synthetic path multiplied K/V loads and support checks by eight
query heads sharing one physical KV head. It also ran ~10 block barriers
per causal row and computed the same two exp terms in all 256 channel
lanes. A better count alone does not bridge that architecture to stock
native staged Q8: stock dequantizes blocks then uses group-strided
batched matrix products with FP32 accumulation and block softmax (or the
own fused backend), reusing the same rows over many queries. The 18 ms
synthetic missing-arm value is not a native comparison.

A separate evaluate_tile_grouped API reuses the same checked membership,
component decoder, and all-heads-or-none staged fence/status/publication.
One 256-lane CTA owns all eight query heads of one physical KV head for
one query. Each lane reads/dequantizes its K and V once and shares across
its eight register accumulators. One lane computes the online-softmax
weights for all heads and publishes them through a barrier. Per-head
dot-tree/addition and recurrence order are retained, without asserting
compiler/device arithmetic parity. Compared with the old sparse source,
the logical K/V component calls and CTA-level membership checks fall 8x,
and exp evaluation duplication across lanes falls 256x. The geometric
causal support and distinct referenced bytes do not change. This is not
measured DRAM traffic. Shared-memory/vgpr metadata after standalone gfx1030
compile is 16,576 B/114 for grouped versus 2,048 B/46 for the original
uncounted variant; private segment remains 0. This occupancy trade-off
and remaining 10 barriers/row are real, so avoid an assumed speedup.
The old witnessed route does not select the grouped kernel.

If needed, first establish numerical equivalence on the existing full and
fixed-missing synthetic fixture (all cells, then a nonconstant-score CPU
oracle), not a model suite. A native-comparable follow-on should amortize
K/V over query tiles as stock does, e.g. canonical contiguous kept spans
feeding grouped packed matrix products and a causal span-aware softmax.
Do not use this FP64 scalar proof kernel as a stock native benchmark
substitute or change omission policy to make it look faster.

### Prepared, not executed: grouped-only qualification

A separate --tile-grouped-device arm calls only the grouped reader. It
checks exact 524,288-cell outputs per all-support/missing route using the
analytic constant-score fixture, then all cells against a separate
nonconstant-score exponential-moment oracle on the same q/2-KV layout.
A poison in the fixed omitted physical block must leave missing outputs
unchanged; when admitted by full support it must reject without touching
the whole output sentinel. A passing run must end with exactly one
BFLA_STAGED_TILE_GROUPED_PASS record, exact_cells_per_route=524288,
weighted_cells_per_route=524288, poison_isolation=pass, two positive
diagnostic timings, and independently waited exit 0. No old route is
re-executed. Timing is descriptive, grouped-vs-grouped, and the witness
does not report hardware K/V traffic.

### Next mechanism, not another scalar variant

Batch selected queries sharing the same canonical kept block set for one
staged GEMM dispatch. Gather each physical K/V span once into packed
FP16 work in stock order; retain absolute row index and per-query causal
end as explicit device metadata. Form grouped score tiles, apply the
causal/span mask before online block max/sum, and accumulate each V tile
only with valid normalized weights. Future-tail poison and all-support
stock-shaped staging are structural controls; never zero future cells by
reading them first when the contract requires no read. Fixed exact two
KV groups, layer and stream ownership stay unchanged. Count packed/gather
work, duplicated groups and both GEMMs before claiming benefit. Next
test should be a model-free staged tile with all-support and fixed
missing-block controls and an independent causal oracle, not more FP64
scalar loop optimization or any new selection tuning.
