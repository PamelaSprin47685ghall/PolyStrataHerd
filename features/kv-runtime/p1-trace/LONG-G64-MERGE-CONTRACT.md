# Tiled G64 attention: numerical and ownership checks

For a nonempty tile of paired scores/values, let `m=max(score)`,
`s=sum(exp(score - m))`, and `w=sum(exp(score - m) * V)` per channel.
For disjoint tiles, choose `M=max(m_t)`; the exact summaries at that
reference are `sum(s_t * exp(m_t - M))` and
`sum(w_t * exp(m_t - M))`. Expanding the products proves that the
normalized result is unchanged by a partition or permutation **of the
same uniquely paired rows** in real arithmetic. Handle empty summaries
as identities before exponentiating; subtracting two negative infinities
would produce NaN. For finite f32 Q/K/V and this shape, the FP64 dot
and weighted sums do not approach FP64 overflow, and there is always a
unit shifted weight from a maximum score. FP64 rounding, tiny shifted
mass underflow, merge ordering and FP32 output rounding can yield
numeric differences; none permits a different row, missing data or
nonfinite output. The synthetic CPU comparison uses 1e-12 for the
FP64 proof fixture, not a live runtime or quality gate.

The actual reader is stricter than the permutation proof: ranges are
canonical, ordered, nonoverlapping and end at the query plus one. K and V
retain the exact same layer, physical head and absolute row. Swapping V
between rows i/j changes the numerator by
`(weight_i-weight_j)*(V_j-V_i)`, even if both data slices remain finite and
the softmax mass is unchanged. The swapped finite witness demonstrates this
distinct failure, not an allowable rounding difference. Prepared read
capabilities remain bound to the live ledger/lease, and future or discarded
rows must not be fetched. A late invalid K/V, dispatch, fence, copy or stale
owner observation aborts publication, even after a valid earlier tile.
Discardable scratch is not final output. If a device fence is uncertain,
the caller must keep its storage live and terminate or retire the private
session; a sentinel host output alone says nothing about resource lifetime.

Run the standalone CPU test with C++17 and the private KV includes.
It enumerates both signed-key heads, all six paired row permutations, all
four contiguous partitions, and 256 output channels (12,288 comparisons).
Its six late fault injections each exercise the actual CPU tiled reader
in both committed and prepared modes. The HIP dispatch/fence/copy failures
are mocks at the loader status boundary, not real device error injection.

## Next private integration, not admission

1. Start with an isolated file-backed Sage **observer** under the current
   short dispatch bound. Own one explicitly selected attachment at the
   existing Qwen35 full-attention boundary, mutually exclusive with other
   replacements; native output stays authoritative for this shadow. Do not
   adapt the serving launcher, lift the cap, or select a route on fallback.
2. Capture the actual post-RoPE K/Q and native-domain V at the pinned call
   boundary on the same explicit non-null stream, before any scratch reuse.
   Verify native format, layer IDs 3,7,...,39, exact head/row slices and the
   pointer lifetimes. Use known G64 and pinned Q8 V packers, per-row statuses
   and a completed fence before validating the shadow lease. Bind the
   independent fixed arena and one bounded scratch block to the active device
   and sequence generation. An 8K minimum layout allocation, if used, does
   not imply the engine processed 8K.
3. Run one model-backed prepared self-read across a tile boundary, then
   query the same rows as committed only after the observed successful native
   step. Use the same packed bytes for a scalar unpack-and-score oracle,
   including Q/physical head mappings. Report structural receipts and
   pre/post outputs separately from comparison to native logits; a shadow
   score is not a production-quality test.
4. Require terminal diagnostics for stale generation, invalid late tile,
   failed copy/fence and rejected suffix. Observe a verified native accepted
   endpoint and completion before any shadow commit. If any observed layer
   fails, invalidate/discard the shadow reservation and stop the isolated
   run; do not claim native state rollback from a shadow rejection. Add a
   device-backed authority path only after this observer proves matching
   row ownership, completion and failure behavior, independently of other
   features.
