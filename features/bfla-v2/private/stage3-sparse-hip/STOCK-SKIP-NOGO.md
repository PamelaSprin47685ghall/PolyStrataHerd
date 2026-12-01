# Stock-tiled skip gate, static only

Keep the warmed packed prefill result as NO-GO; don't wire or rerun it.
Stock median was 317.375 us and packed-kept 729.2535 us on the one
128-row fixed fixture, with identical 2 MiB detached publication.
The predeclared median paired kept/stock limit 0.85 implies a rough
270 us total target at that median (269.76875 us), not a new threshold
or a substitute for the paired decision. If T=F+V models retained
fixed cost and K/V-row-scaled work, removing one of four blocks saves
at most 0.25V in this *linear* planning model. For extra overhead H,
H <= 0.25V - 0.15T; at least 60% of stock time must be row-scaled
even for zero added overhead, and the most optimistic headroom
(all time scales) is 31.7375 us. These are budget heuristics, not a
kernel bound or measured phase breakdown.

## Actual seam and why the public entry cannot do this

The pinned Qwen35 default staged route reaches
strata::poly::attend_batch, kernels.cu:5023 onward. It groups Q once
at ~5126, then determines contiguous physical row and count in the
loop at ~5136, before Q8 dequant (~5190), QK (~5201), absolute-row
softmax (~5205) and PV (~5209). The useful skip seam is *before*
dequant and QK in that loop, while keeping a single owner stream,
one Q grouping, one output ungroup/publication, and the already
admitted no-bias/non-ring handoff. A change at the later softmax,
WO or att_ handoff is too late to avoid the work.

The retained kernels object exposes attend_batch and a dequant
device stub, but the group, softmax and ungroup device stubs are
translation-unit-local. The public entry supplies a contiguous
window or circular ring, neither of which represents the kept
[0,128)+[256,512) interior hole. Passing an attention bias, weighting
rows to zero or using a later gate still pays dequant and both
products; taking a narrower window changes hard sink/local support.
BLAS interposition cannot make the earlier dequant free, preserve
absolute mask metadata, or eliminate work without changing the
underlying producer. Don't rely on private stub addresses.

Two native attend_batch calls, one per span, are not a no-duplication
route: both regroup Q, both ungroup full tiles, and they privately
normalize. Their ml_out maxima/sums are insufficient to recover
the per-row rounding against the *single* common active max:
round_half(exp(score-Mspan)) * exp(Mspan-Mglobal) generally differs
from round_half(exp(score-Mglobal)); post-PV output doesn't retain
the rows needed to repair that. The stock online **blocked** rule
is legitimate when those block boundaries are an admitted math
contract, not a proof of equivalence to this fixed one-block case.

## Cheapest future path, blocked in this checkout

A truly no-copy, stock-shaped solution for this fixed common hole
could expose already-owned packed K/V views, logical [0,384)
mapping monotonically to original [0,128)+[256,512), and invoke
optimized stock in compact coordinates (query start 384-128=256).
All holes are before the first query, so original row < original
exclusive endpoint iff its compact index < compact endpoint.
This preserves one Q grouping, one QK/PV per retained cell, half
exp at the common active max, and stock writes directly to caller's
output; no per-eval 2 MiB extra clone. It is not a general solution
for query-varying masks or holes within the query tile.

Existing contiguous Q8 allocations/metadata do not expose an
independently admitted aliasable compact view. Even a virtual-memory
proposal would have to prove physical handle custody/granularity
for both 64 KiB code blocks and **4 KiB scale blocks** in each K/V
plane without allocating/copying scales or reading other blocks.
The pinned runtime exposes no such proof; this is not an instruction
to alter allocation/runtime, manipulate aliases or run a GPU test.
An alternative needs a genuine span-aware stock producer seam or a
bounded resident compact representation kept coherent across actual
stores, with no repeated data movement charged outside the timer.
Neither exists at the admitted private upstream-untouched edge.

Therefore this exact stock compatible skip is **blocked** under
current constraints. Do not tune omission, invoke an alternative
FP32 kernel (changes pinned staged-half arithmetic), call stock
twice, or insert another generic pack. Reopen only if pre-work
compact-view ownership or a supported stock span input becomes
concrete, and if an accounting plan fits the existing warm paired
gate. No device activity or rerun was needed for this conclusion.
