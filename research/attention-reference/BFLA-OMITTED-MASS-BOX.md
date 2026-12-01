# CPU-only decoded-key box estimate

No serving route, controller, threshold or numerical certificate. This
is a dot-only diagnostic over the exact native Q8 representation
decoded into reals. It does not model the native staged half rounding,
bias, softcaps, or other score terms.

Canonical Stage2 quota, ordering, exact causal occupancy and mandatory
sink/local/current support are validated first. Absolute omitted counts
are then the complement of those spans in [0,q+1); each block's exact
contribution count is its clipped interval length, never the physical
tile width. In today's policy the only partial span is the **kept**
current block, so an attempt to omit it is a structural failure, not
an input on which the estimator makes a prediction.

The caller attests engine, layer, block, stream, generation and exact
eval span of the immutable key source. The helper requires exact
domain equality, matching ready horizon and derived GQA head, and
cannot accept caller-provided cached extrema: it decodes the selected
physical KV head and rebuilds the dropped boxes on the exact causal
interval on every call. This rejects mismatched metadata, not a caller
that relabels stale bytes or mutates the backing. It makes no device
fence/fit claim and is linear in visible decoded key coordinates.

For a dropped block with coordinate endpoints l_j,u_j, every row k
satisfies q·k <= sum_j q_j*(u_j if q_j>=0 else l_j). Multiply by finite
nonnegative scale to get U_b. With a common exponent shift M, monotonicity
gives Z_D <= sum_b count_b exp(U_b-M) = U_D. Kept scores are individually
computed, so their shifted sum is an equality (hence a lower bound
L_K in real arithmetic). D/(D+K) increases in D and decreases in K;
therefore m <= U_D/(U_D+L_K), independent of where the extrema were
attained. Mixed signs matter; a maximum-coordinate-only box is
invalid for negative query coordinates.

Long-double arithmetic here is **not** directed outward; the estimate
is not certified even when it exceeds the exact diagnostic reference
in tests. It can be loose even well below 1 because endpoints may occur
on distinct rows. No returned value declares any pruning safe. A
nonfinite score, shifted underflow, or value numerically
indistinguishable from a trivial bound of 1 produces no reported
estimate. Exact empty complement is reported as zero structurally.

The standalone strict C++17 UBSan fixture compares both GQA groups
against the separate exact-omission oracle, including opposing
coordinate signs; it also checks stale generation/layer, wrong head,
unsupported scoring, negative and zero scale, trivial floating
result, duplicate support, exact partial tail, and poisoned future
rows (not read until claimed visible).
