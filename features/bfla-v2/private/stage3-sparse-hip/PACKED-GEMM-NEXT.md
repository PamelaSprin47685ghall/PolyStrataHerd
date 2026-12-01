# Fixed query-tile packed GEMM, private

The pinned stock default Q8 staged route in kernels.cu:5075–5224
(two KV groups, D256, no STRATA_HIP_PREFILL_FP32 override) groups
queries as (KV group, token, head-within-group), rounds Q and
dequantized K/V to FP16, runs a grouped GEMM with FP32 accumulation,
makes FP16 unnormalized max-centered exponential weights, runs its
second FP16/FP32 GEMM, then divides by the FP32 sum of the rounded
weights and ungroups. Do not normalize before converting to half.
The one-block comparator must prove stock fits all 512 K/V rows in
one block or preserve stock's actual blocking and rescaling.

The compile-only q8_packed_gemm_fixed.hip binds the same direct
hipblasGemmStridedBatchedEx FP16/FP32 products and checks the exact
owner stream/host scalar mode. It does not allocate buffer or launch.
QK (T,N) is [M,1024,256], PV (N,N) is [256,1024,M], two physical KV
batches; interleaved K/V leading dim 512 with batch offset 256 and
group-major Q/result. Scale QK by 1/16 and use zero beta.

The CPU contract checks the exact fixed membership, [0,512) vs
[0,128)+[256,512), with per-query exclusive cutoff 385..512.
Its active prefix is exhaustively compared against old fixed spans.
Require finite Q and a decoded K/V magnitude <=65504 before rounding
to half. Unscaled dot <=256*65504² and numerator <=512*65504, both
finite in f32. At least one max row contributes exactly one; sum is
in [1,512] if all rounded max-centered weights are finite in [0,1].
Check actual product results; never attempt to zero-mask invalid K/V
after it becomes NaN: 0*NaN is still NaN.

| Account per 128-query tile | Full | Fixed missing |
| --- | ---: | ---: |
| Physical K/V rows | 512 | 384 |
| Q8 gather code+scale bytes | 557056 | 417792 |
| FP16 K+V writes | 1048576 | 786432 |
| FP16 grouped Q writes | 1048576 | 1048576 |
| QK FMA | 268435456 | 201326592 |
| PV FMA | 268435456 | 201326592 |
| FP32 score bytes | 4194304 | 3145728 |
| FP16 weight bytes | 2097152 | 1572864 |
| Active/masked score cells | 918528/130048 | 656384/130048 |
| FP32 grouped output bytes | 2097152 | 2097152 |

Exact algorithmic extents, not traffic or speed. Fixed device pipeline
next: validate membership/pack and round, QK, absolute mask and
softmax, PV, divide/ungroup into detached tentative, checked status
copy after validation fence, then publish once and completion fence.
The dense product evaluates inactive cells. Mask against absolute
positions before max, weights or sum. No gather touches omitted rows
or anything beyond tile terminal 512. This matches stock's tiled
physical union; it is not no-touch for each earlier query. Use a
valid finite within-tile future sentinel to prove no influence on
earlier outputs; an invalid half payload or an entirely unadmitted
outside-tile row is a different condition.

Next cheapest real comparator: standalone optimized stock
strata::poly::attend_batch + retained pinned kernels object (no model
or hook), same resident fixture, matched room/blocking, HIP library
and stream. First compare both all-support paths and an independent
causal oracle on fixed missing. Only then time stock native full vs
packed missing end-to-end: membership, both GEMMs, pack/mask,
status/fences and publication. No additional scalar reader replay,
quality threshold tuning, or device use now.

## Standalone stock comparator implemented

The fixed no-model comparator now links the retained pinned actual
kernels.cu.o and calls its real attend_batch on the identical resident
Q8 backing, owner stream/hipBLAS and 128x16x256 shape. Stock receives
enough K/V workspace for 512 rows, score capacity for 682 rows before
the 16-row alignment, and its 8 MiB output limit admits this tile.
The packed arms use their own detached publication, not any engine.

The one nonconstant-score fixture puts a strong finite K/V at row 400:
query 399 must not see it. It computes an independent absolute-causal
CPU oracle and includes discrimination for prematurely normalizing
the weights before half conversion and incorrectly rounding the
post-PV division down to half (stock leaves that division in f32).
It covers 524288 output cells per arm; CPU-only runs that oracle
without any device API. GPU admission later would require the stock
full vs oracle, packed full vs stock and oracle, packed fixed missing
vs oracle, all finite, small fixed synthetic f32 comparison budget.
No launch happened as part of the compile/link work.

The measured packed segment would include 4096/3072 bytes (full/kept)
of row-index upload, Q+K/V pack, two GEMMs, causal max/rounded weights
and mass, divide/ungroup, both fences, one status transfer and a 2 MiB
publication D2D copy. Stock uses its own completed output directly
and one completion fence. Fixture allocations/uploads and post-run
CPU readback/comparisons are outside each sample. Each timing is
descriptive only, and timings do not qualify model or native release.

## Warm balanced architecture gate (predeclared, not run)

The cold-first 406 ms stock sample is unusable as a speed denominator.
The independent warm-only driver uses exactly two untimed full calls
per route and six timed balanced blocks, each containing stock,
packed-all and fixed-kept, with all six permutations used exactly
once. On the same resident fixture, HIP library, handle and stream,
both competitors synchronize completion of compute and copy the
same 2 MiB from a detached result into the same final buffer, then
fence it. Packed additionally pays its real status transfer and all
membership, pack, causal mask, half-weight and divide work. Initial
NaN fill and full-result finite custody check are outside the timer
for both; this is not a numerical oracle replay. A new failure
invalidates the one process; never silently drop a sample.

The offline reporter requires all 18 ordered samples and complete
custody, records raw durations, median, min, max and MAD by route,
and gives paired kept/stock per block. Predeclared *private wiring*
go gate: median of six paired kept/stock ratios <=0.85 and kept
faster in at least five of six blocks. Smaller or inconsistent
improvements do not justify integration on this fixture. The 15%
margin reserves space for integration cost not in this synthetic
slice. It is neither a tuned cutoff nor a performance/production
acceptance guarantee. No thresholds, memberships or binary choices
are fit after seeing timings. A separate future device authorization
is required even for this fixed warm diagnostic.
