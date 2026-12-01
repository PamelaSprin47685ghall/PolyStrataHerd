# BFLA Stage 3 native-Q8 full-support pre-gate CPU oracle

This bridge is an offline, bounded, single-logical-token oracle. It
takes an already projected/normalized post-RoPE Q [16 heads][256] and
an external same-representation native Q8_0 K/V prefix. It never
changes an engine output, copies a live device pointer, selects sparse
support, reaches forced decode, or establishes performance.

## Representation, coverage and publication

Use the pinned resident Qwen35 arrangement (no ring/alternate stride):
each K or V code plane has [row][2 physical heads][256 signed codes],
and its scale plane has [row][2 heads][8 binary16 scales] with groups
of 32. The source from one native write is immutable for the duration
of the comparison. Match the captured layer, generation, query, row
horizon and native branch independently before calling; the host
oracle cannot attest source ownership itself.

The validated span list must equal the canonical, sorted, full support
for query q: every absolute row in [0,q+1) exactly once, grouped by
the supplied block size. Reject omissions, duplicates, reorder,
future and final-block padding regardless of size. The final span
may be partial but ends exactly at q+1. Extra captured rows may be
present in the immutable planes, but will never be read for this
query. Malformed extents, non-finite queries/scales/output or a
reserved -128 code reject the tensor. Positive zero scale is valid,
including finite codes that reconstruct to zero after scale underflow.
Q heads 0–7 map to K/V head 0; 8–15 map to 1, with original Q-head
order preserved in the output. Score scale is 1/16 for D256.

Each row updates a running maximum, mass and 256-wide weighted-value
sum in double precision. Rescaling by the difference from the new
maximum gives the same real-arithmetic sum as ordinary softmax;
no row score or V table accumulates with sequence length. Working
arrays are one 4,096-wide tentative FP32 output and one 256-wide
FP64 accumulator; accounting excludes caller occupancy, query,
K/V backing and containers. Output copies to the caller only after
all heads and normalization pass, so a malformed second physical
head cannot leave a half-published tensor.

`compare_pre_gate` computes max absolute and RMS differences on two
finite pre-gate tensors. It does not attach a pass threshold. The
host arithmetic directly reconstructs code×scale, not every native
HIP kernel intermediate. In particular, the pinned staged path may
narrow K/V into binary16 work buffers; routes can also reduce scores
and intermediate softmax differently. Match that declared arithmetic
policy or report deviations separately from byte-backing and
coverage checks; do not require model-wide bitwise equality as a
proxy for exact causal coverage.

## Host evidence and next native comparison boundary

The test independently computes materialized dense normalized
probabilities from the very same known packed bytes, with nonzero
queries and values, distinct physical heads, normal/subnormal/zero
scale values, active-block clipping and extreme finite scores. It
poisons future bytes and confirms no reads; advancing the query into
that row is rejected atomically. It also tests failure in the later
physical head, all malformed span forms and short plane lengths.

Once ready, use a separate private probe after the original Q8 store,
and compare the observed native and candidate tensors *before*
`mul_sigmoid` and `lin(B.wo,...)` using matching post-RoPE Q and
exact Q8 rows, not a recomputed cache or separately quantized V.
Read/witness only after the required stream order/completion; do not
borrow scratch out of lifetime. First run short and staged cases
separately, check all 16 heads and every row, and leave replacement
and sparse routing disabled when there is no admitted comparison.
Stage 1→2 live prefix remains an independent host contract and is
not required by this full-support probe.

```sh
c++ -std=c++17 -O2 -DNDEBUG -Wall -Wextra -Werror -pedantic \
  -fsanitize=undefined -fno-sanitize-recover=all \
  -Ifeatures/bfla-v2/include features/bfla-v2/tests/stage3_q8_full_test.cpp \
  -o /tmp/herd-bfla-stage3-q8-full-test
/tmp/herd-bfla-stage3-q8-full-test
```
