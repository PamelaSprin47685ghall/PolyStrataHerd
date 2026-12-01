# BFLA Stage 2 private prefix-only host contract

`features/bfla-v2/include/bfla_v2/stage2_prefix.hpp` provides a bounded
CPU selector, not paper shared-tile parity, runtime wiring, or a device
result. Native Q8 remains the backing; a sparse result specifies exactly
which absolute intervals a future reader may access.

* Inputs are one compact feature (32 scalars) for the first and only
  logical query token, explicit prompt/forced phase, absolute eval span,
  and total declared prompt length. Repeated packed lanes are that one
  token's multiplicity, not multiple query descriptors. A forced call is
  native, must be a singleton, and must start at or after prompt end.
* Choose protected-tail origin from full prompt length in the fixed
  reference packed geometry. An eval ending after that origin uses
  native for its entire span, including any part before the cut. No
  index lookups or optional selections on those routes. Split invariance
  applies to sparse spans that stay on the unprotected side; intentional
  native routing of a protected straddler is a documented exception.
* Given block size (B) and query position (q), pass exactly
  (lfloor q/Bfloor) completed block features from the same ordered
  prefix, with exclusive endpoint (Blfloor q/Bfloor). Not even a
  fully computed current block enters the scorer. No missing block,
  extra feature, future query, or padding can influence optional ranking.
  The Stage 1 dense vector supplies source ordering; this host oracle
  cannot authenticate the layer, generation, or stream.
* Mandatory support is the union of blocks intersecting sink, aligned
  local windows, and current. Compute ratio/min/max in token units on the
  absolute visible prefix (q+1), then ceil to blocks exactly once.
  Refuse infeasible mandatory budgets. Rank optional historical blocks
  by existing single-token E4M3/query score, descending score then
  increasing block ID. Emit sorted half-open absolute occupancy spans;
  the active block ends at (q+1), not allocation or block end.

An end-of-eval Stage 1 snapshot is **not** an in-flight prefix API. The
current observer also refuses snapshots while an eval is active. If
a chunk straddles a historical block boundary, a later query can need a
block completed earlier in the same chunk. A future device integration
must provide a transaction-local, same-stream historical block view
whose completion and exact frontier were validated before selection;
otherwise admit only safe spans or fail closed. Do not reinterpret a
future-containing pool as an earlier block, expose unaccepted state to
ordinary readers, or silently widen sparse support. The simulated
split fixture uses 4 rows/block to make the boundary explicit; it does
not change the 128-row Stage 1 private model profile.

```sh
c++ -std=c++17 -O2 -DNDEBUG -Wall -Wextra -Werror -pedantic \
  -fsanitize=undefined -fno-sanitize-recover=all \
  -Ifeatures/bfla-v2/include features/bfla-v2/tests/stage2_prefix_test.cpp \
  -o /tmp/herd-bfla-stage2-prefix-test
/tmp/herd-bfla-stage2-prefix-test
```

## Stage 1 host bridge

`Shadow::store_with_prefix` is an explicit alternate observer API, not
called by the current native replay. It calls the native producer once,
requires successful prompt capture and pooling, and then invokes a
same-layer consumer with an opaque lease. For query `q` inside that
exact eval, `copy_historical_prefix` checks engine, block, layer, span,
phase and live lease and deep-copies only blocks below `floor(q/B)`.
A copied lease does not prolong that scope, cannot grant access in a
subsequent layer or eval, and is revoked on normal return or failure.
Forced stores do not offer a lease. Existing ordinary index snapshots
remain unavailable during eval, and a failed eval poisons the original
observer. The copied prefix is temporary computation input, not a
committed publication; consumers discard their copies/results if the
outer eval fails. The bridge is serialized, not thread-safe.

With the 8K cap and B=128, a selection copies at most 63 completed
features (each 32 FP8 codes plus one double scale, excluding allocator
and container overhead). This is deliberately correctness-first host
cost, not a GPU attention design or a throughput claim; a later
same-stream device view can avoid repeatedly copying the prefix. The
dedicated host regression starts an eval at position 120 and finishes
at 140. Although the transaction completes block 0, query 127 cannot
view it as historical, while query 128 can; Stage 2 emits active block
occupancy ending at 129. The regression also covers identity/span
mismatch, stale tokens, capture or consumer failure, failed end
position, and forced mode.
