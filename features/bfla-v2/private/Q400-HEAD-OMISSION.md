# q400: what the aggregate omission receipt can prove

This is one read-only diagnostic at layer 3, absolute query 400. The captured
tile ends at 512, but both CPU oracles read only the same packed causal Q8
prefix `[0,401)` and the same post-RoPE query. This receipt keeps
`[0,128), [256,384), [384,401)` and drops only `[128,256)`. The actual GPU
output is the original dense path; the CPU difference does not measure a
sparse replacement, post-gate output, or end-to-end error.

For one head, with the same scores and values on both supports, let
`m = Z_drop / (Z_keep + Z_drop)`, and let `mu_keep` and `mu_drop` be the
conditional softmax-weighted means. Exactly in real arithmetic,

```
full - kept = m * (mu_drop - mu_keep).
```

The code accumulates means/mass in long double from the shared score inputs,
computes an identity residual, and then casts the two means independently to
float before reporting differences. Consequently, the nominal ratio of the
logged maximum difference to the maximum reported mass is `0.5081514791`,
not an exact or head-specific lower bound on the underlying conditional-mean
gap. Before casting, for the coordinate attaining the logged maximum, a
conservative computed-mean gap bound subtracts both cast errors, the binary64
subtraction error and the applicable long-double identity residual from the
logged maximum, then divides the nonnegative remainder by an upper bound on
mass. A statement about exact real softmax additionally needs a bound on
oracle arithmetic. The residual is computed but was not serialized by the
original receipt, so the ratio should be described as approximate.

For this exact aggregate, under IEEE round-to-nearest there is a tighter
cast-only bound than the worst-case Q8 value range suggests. The logged
binary64 difference is `12078379 * 2^-26`. If both rounded endpoints had
absolute value at least 0.25, they would be on the `2^-25` grid. A difference
below 0.18 implies same sign and magnitudes within a factor of two, making
their binary64 difference exact (Sterbenz's lemma), a contradiction with the
odd numerator. Thus the smaller magnitude is below 0.25 and the other below
0.43. The two half-ULPs contribute at most `2^-27 + 2^-26` (~2.24e-8)
to this coordinate's difference; binary64 subtraction adds at most
`2^-56`. This controls the cast stage, not the unlogged oracle residual.

For 16 query heads of width 256, with each head's rounded-oracle max `a_h`
and RMS `r_h`, the global values obey `A=max_h a_h` and
`R^2=sum_h(r_h^2)/16` (up to reduction rounding). Also
`a_h/16 <= r_h <= a_h` and `A/64 <= R <= A`. None maps the worst
head to the largest mass: the conditional means differ independently with
head and coordinate. The existing transcript has all 16 masses but only
global max/RMS; original model logits cannot supply the missing CPU oracle
values. Do not reconstruct a per-head table from this receipt.

The private host report now has per-head mass, max absolute omission
difference, RMS, and first maximal channel (empty for an exact head).
A future already-planned observation can serialize those rows separately
from the unchanged original q400 receipt and check aggregate recombination.
For a pre-cast numerical certificate, also retain the oracle identity residual
and maximum cast error, tied to the same query, support, and packed backing.
No extra GPU run or quality-gate change is needed for this analysis.

## Optional V2 sidecar contract (CPU implementation)

`stage3_q400_heads_v2.hpp` exports a single ASCII JSON record from the exact
accepted in-memory shadow report. It recomputes the rounded-oracle aggregate
and all 16 head summaries from that report's full and kept arrays, requires
them to agree with the stored report, and pins the q400 causal support and
shadow-only comparison domain. Both possible canonical choices of the
non-mandatory complete block remain valid. The omitted interval is its exact
complement; the future staged rows are never part of either oracle. Heads
are serialized in query-head order, with the lowest maximal channel on a
nonzero tie and a null channel only for an exact-zero head.

`stage3_q400_heads_v2.py SIDECAR VERIFIED_OBSERVER_LOG` independently checks
scope/support, matches all 16 masses and kept-aggregate values to the
already-verified *same observation* V1 record, checks per-head max/RMS
feasibility, and recombines the global max and squared RMS. Its relative
RMS consistency budget is 4096 times binary64 epsilon (accounting for
different ordinary reductions); it does not gate output quality. Without
the original oracle arrays, it cannot independently prove the channel
coordinates or head metrics. Equal V1 aggregates can also come from
different arrays, so consistency is not process identity. A future fresh
runner should write the sidecar only after verified native finish/close,
preserve V1 stdout, and archive an independently pinned same-run manifest
covering the sidecar and observer transcript after the V1 pair checker
passes. The exporter does not include the uncast arithmetic residual, so
this is not a real-softmax or pre-cast certificate.

No runner currently emits this sidecar, and nothing here updates or
reconstructs old V1 artifacts. Test the wire format and exporter negatives
with a CPU-only fixture from the repository root:

```sh
d=$(mktemp -d)
g++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=undefined \
    -fno-sanitize-recover=all -Ifeatures/bfla-v2/include \
    -Ifeatures/kv-runtime/include features/bfla-v2/tests/stage3_q400_heads_v2_test.cpp -o "$d/check"
python3 -B features/bfla-v2/tests/stage3_q400_heads_v2_test.py "$d/check"
```
