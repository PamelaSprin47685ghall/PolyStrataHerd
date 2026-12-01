# P1 static long G64/Q8 storage arithmetic

This isolated CPU plan maps an explicitly budgeted static arena for existing
G64 K and native Q8 V, not K5 and not a replacement for the live cache.
Supported arithmetic capacities are 8,192 through 524,288 rows for one
sequence. Actual runtime admission remains unchanged.

- Only upstream full-attention IDs 3, 7, …, 39 map to one of ten
  disjoint layer regions. Each K head owns adjacent code and scale planes
  (128 code bytes and 8 scale bytes per row). Each V plane uses contiguous
  token-major 2-head rows (256 code bytes or 16 scale bytes per head).
- Checked total bytes are `rows × 816 × 10`: 63.75 MiB at 8,192,
  255 MiB at 32,768, and 4,080 MiB at 524,288. Explicit byte budget must
  cover this before making a plan. This excludes scratch, allocator
  alignment or granularity, weights, expert cache and other engine state.
- A slice is a strided span; its extent encloses gaps owned by the other
  V head and is **not** a contiguous copy length. The last byte is
  `offset + (count-1)*stride + row_bytes - 1`; the checked full region and
  bounded row range ensure each term fits and the result remains inside
  the arena. No address/pointer is created, and a caller must obtain
  correct device alignment and provide backing storage separately.
- Address existence is not visibility. The existing
  `SequenceLedger` must own the stream-validated publication. The CPU
  test reserves the entire arena while only permitting a validated
  committed prefix to become eligible for reading; a null backing
  pointer remains invalid. Layer writes must finish their same-stream
  status checks before publication; a failure must not expose a prefix
  assembled from a mix of committed and uncommitted layers. Poison or
  roll back via the adapter rather than changing the arithmetic plan.

The current short G64 owner materializes `[0, view.rows)` as native
post-RoPE FP16 K before calling the native reader. Simply increasing its
fixed cap would allocate a 512 MiB decoded K prefix at 524,288 *per
concurrent staging buffer* (one two-head layer), plus all other scratch,
and does not establish workable residency, throughput or no fallback.
At 8K the corresponding per-buffer K payload is 8 MiB, which permits
a bounded first design experiment if other budgets fit. An eventual
context-independent scratch implementation must decode bounded key
tiles from this arena, query only causal positions in each tile, and
merge per-query K-score/softmax/value accumulators before publishing
attention output. It cannot call the current full-prefix native adapter
on every tile unchanged. Keep the engine-selected provider's packed V
authoritative as well.

Standalone CPU test; allocates no model or arena:

```sh
g++ -std=c++17 -O2 -Wall -Wextra -Werror -pedantic -fsanitize=undefined \
  -Ifeatures/kv-runtime/include features/kv-runtime/tests/long_g64_layout_test.cpp \
  -o /tmp/long-g64-layout-test
/tmp/long-g64-layout-test
```
