# Private BFLA Stage 2→3 CPU diagnostic; no selected runtime path

`sparse_stage3_diagnostic.hpp` composes only the existing host building
blocks. A `Session` fixes the original engine/stream identity, exact
prompt length, Stage 1 geometry, and Stage 2 policy before eval. An
opaque ticket comes from the same successful native-store simulation
and Stage 1 prefix capture. It can neither outlive its callback nor
borrow history from another block/layer or query span. Forced decode
is never offered a ticket, and a wholly protected or straddling prompt
chunk cannot enter the diagnostic. This does not select or alter any
live route.

One supplied, already captured absolute row of normalized post-RoPE Q
is compacted using the existing query-head-averaging rule. Stage 2 gets
only completed historical pools before that query's containing block.
Its selected occupancy is independently checked for exact token-unit
ratio quota, sorted/unique absolute full blocks, exact clipped current
tail, and mandatory sink, aligned local, and current rows. Missing
coverage, extra padding/future, order errors, and infeasible quota are
errors rather than widened support or silent dense fallback. The exact
ready horizon of the private copied backing is the original store end;
the tensor comparison clips it to query+1 before decoding any K or V.
This prevents even a same-eval completed future row from being read.

Both full and retained values use scores from the same copied native
Q8 K and same Q row, using D256 scale 1/16 and physical head q_head/8.
Both decode the same packed Q8 V. The omission report compares full
softmax, renormalized kept rows, and dropped mass in that fixed
representation. The host test crosschecks full output against the
separate full-support Stage 3 oracle; it does not assume native
short/staged HIP intermediate parity, impose a quality threshold, or
claim a performance benefit.

The copied host operands are supplied by the trusted experiment
adapter. Exact layer/stream/eval metadata, source kind, extents, and
causal bounds are validated, but an allocation owner must still prove
the actual byte provenance, matching capture completion and immutable
lifetime. A CPU source enum or successful diagnostic is not a device
fit receipt. This bridge never reads device memory, chooses kernels,
changes scratch or native output, or qualifies an unsupported GPU
branch. Per-head score scratch is one visible prefix under the fixed
8K host envelope. Device fit, bounded native scratch and explicit
route admission remain separate work.

The standalone regression exercises a prefill chunk [350,430) that
completes block 2. Query 383 cannot rank block 2 as prior history,
while query 400 can; the latter clips readable rows to [0,401). Future
K/V poison is ignored at 400 and rejected if the query advances to
401. Tests include copied-vs-causal horizons, mismatched
stream/layer/block, stale tickets, forced and protected-straddling
rejection, missing mandatory rows, invalid support quota, reorder,
duplicate, holes and padding. No live or immutable replay artifacts
are used.

```sh
c++ -std=c++17 -O2 -DNDEBUG -Wall -Wextra -Werror -pedantic \
  -fsanitize=undefined -fno-sanitize-recover=all \
  -Ifeatures/bfla-v2/include features/bfla-v2/tests/sparse_stage3_diagnostic_test.cpp \
  -o /tmp/herd-bfla-sparse-stage3-diagnostic-test
/tmp/herd-bfla-sparse-stage3-diagnostic-test
```
