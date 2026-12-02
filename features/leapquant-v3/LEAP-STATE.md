# LeapQuant V3: CPU reference only

This C++17 stage models the scalar-decay rank-one recurrence on one
key-by-value state matrix. The boundary is signed symmetric INT8 residuals,
one residual scale, optional row L2 smoothing and double-precision compensation
factors. The CPU factors use deterministic cyclic Jacobi on a smaller scaled
Gram matrix. Combined with residual coding this is a reference candidate, not a
claim of reproducing the paper's fitted/smoothed codec or of production quality.
No header, object or seam from this directory is attached to strata-poly.

The journal stores only alpha, key and derived delta. Readout computes directly
from the compressed boundary and reverse cumulative products, not division
through a zero decay and not per-query materialization. A step returns output
before any boundary codec rounding; its next state uses the new quantized bank
if and only if the window crossed. See ROLLBACK.md for pending-prefix semantics.

## Native call map (static; pinned d62dfacbe185d)

- engine/src/poly/qwen35.cpp:710 passes projection through FP32 convolution,
  then invokes gdn_step/gdn_step_seqs and the output projection. The seq path
  selects both convolution and GDN buffers by rows_of_ and seq_state. For
  guess rows the snap points to the state after the first row. The bound path
  instead uses snap_bits_/snap_at_; gdn_block_pass is a different operation
  that reads recurrent state and must not silently use this representation.
- engine/src/poly/kernels.cu:3075 normalizes Q/K and pre-scales Q by
  1/sqrt(dim). At :3089 decay is exp(softplus(alpha + dt) * a) and beta is
  sigmoid(beta). At :3110 the key channel i for value j is physical
  s[i + dim * j] within value head h; h maps to Q/K head h % k_heads.
  Feed the reference row-major transpose, not an unchanged byte span.
  Readout uses the newly updated matrix, before the native output norm and
  sigmoid(z) at :3254. The FP64 reference is not native FP32 instruction parity.
- qwen35.cpp:180/187 sizes and assigns packed FP32 convolution+matrix storage;
  :472 copies the layer state to the native checkpoint buffer. engine.cpp:1639
  bind and :1648 copy_seq manage slot ownership; :4208/:4248 save/load native
  state; :7557/:7964 step/keep_step, :8282 read and :8767/:8856 window/keep own
  additional lifecycle paths. No adapter-level hit trace or model tensor
  capture was executed for this mapping.

## Device primitives and acceptance

The optional HIP target provides standalone packed FP32 readout and matrix
materialization. It does not encode a new residual bank, run the model or
claim a speedup. Device buffers, finite prepared values, stream events and
publish coordination belong to a future adapter. It is off by default
(HERD_LEAPQUANT_HIP_REFERENCE), with no engine links, and has a three-shape
device equivalence test. Device launch/execution should be verified separately
from compilation and host tests.

Still required: capture actual native GDN tensors and compare FP32 trajectories;
add device recurrence/boundary encode and verify native convolution, read
marks, slot copy/bind, snapshots, rollback, batch and graphs. A native FP32
mirror earns no capacity-reduction claim. No Sage logits, runtime acceptance
or capacity gate is represented here.

## RX 6800 compact-kernel audit (2026-12-02)

The compact GPU candidate is distinct from the CPU reference described above.
The paired key/query reductions share cross-wave barriers while keeping separate
accumulators. Residual scales that round to FP16 zero now use the smallest
positive FP16 subnormal (2^-24), rather than 1; the tiny-residual upgrade test
checks that a 1e-6 value survives. The same correction applies at window commit.
The 40-step, four-head, W=12/rank-4 GPU comparison against the FP64 recurrence
measured output relative L2 0.00100165 and materialized-state relative L2
0.00194163, both below 0.0025. All 23 existing LeapQuant CTest cases passed.

Paired RX 6800 HIP-event microbenchmark, gfx1030, -O2, four heads, W=12,
rank=4, 5 warmups and 60 repeated calls per sample (including periodic window
commits; input and state buffers are reused):

| Version | decode, 1 row (ms/call) | prefill, 40 rows (ms/call) |
| --- | ---: | ---: |
| 67e81b9, first / last | 0.114925 / 0.115958 | 3.975915 / 3.976036 |
| current, first / second | 0.121005 / 0.121405 | 4.174350 / 4.223851 |

These are synthetic repeated-call timings, not model throughput; the current
candidate was slower in this sample, not a demonstrated speedup. QKV and gate
buffers are modified by calls, so this is not a fixed-input trajectory benchmark.

### Controlled fixed-input comparison

On the RX 6800 (gfx1030, HIP events, `-O2`), each call started from the
same compact state after one seed row and the same seeded QKV and gate inputs.
Those mutable buffers and state were restored outside the event interval before
each call. Each sample used five warmups and 60 timed calls, four heads, W=12
and rank 4; the 40-row call contains window commits. The second sample ran in
reverse version order. Times are milliseconds per call:

| Version | Decode first / reverse | 40-row prefill first / reverse |
| --- | ---: | ---: |
| A: 67e81b9 | 0.030596 / 0.030738 | 4.435420 / 4.500726 |
| B: A plus FP16 underflow fix | 0.030470 / 0.030431 | 4.789863 / 4.791763 |
| C: B plus paired reduction | 0.029020 / 0.029755 | 4.684027 / 4.613387 |

C was faster than B for both shapes in both samples, so the paired reduction
and underflow fix are retained. C's prefill remained slower than A; these
synthetic measurements do not establish a general speedup or isolate the cause
of that difference. The LeapQuant targets built and all 23 CTests passed; the
GPU recurrence measured output relative L2 0.00100165 and state relative L2
0.00194163, both below 0.0025.

T-035 / Design §8.2: paper Eq.7 key-row smoothing uses
`C_i = sqrt(mean_j(abs(R_ij)))`, with an explicit positive zero-row policy
needed before division. For a d-by-d residual it requires O(d²) absolute-value
accumulation, O(d) square roots and O(d²) scaling at encoding; decoding applies
the corresponding row factors in O(d²) work, or folds them into a compatible
quantization scale. Storing 128 FP16 key-row factors adds 256 B/head to the
current 41,024 B/head group-4 absmax layout (41,280 B, +0.624%), before any
alignment or format metadata. Current physical rows index values and columns
index keys, so key-row statistics span the physical value dimension rather than
the existing group-of-four key dimension. Keeping both independently rounded
scale sets adds work and may cancel mathematically if the quantization groups
are wholly contained within a smoothed key row; groups crossing key rows do not
generally cancel. No format change or quality claim follows: §8.2 requires a
smoothing on/off and quantization-axis/granularity ablation first.

## RX 6800 multi-token recurrent state

The 16K ledger recorded **one** `leap_gdn_state_kernel` dispatch per layer
per verify call, not four: 120 dispatches took 71.909756 ms across four
four-token calls. Upstream `gdn_state_reg_kernel<4>` took 1.808640 ms for the
same 120 dispatches. Including the norm, gate, and output kernels gives the
reported +70.104 ms recurrent difference. The one-token continuation proxy
also showed a state-kernel gap: 67.696656 ms vs 1.797080 ms (240 dispatches
each). The old kernel walked the residual and journal again for each row;
its in-place window commit repeatedly evaluated the residual during fitting.

The new compact state walk loads each residual tile once, applies the saved
factors and pending journal, then keeps the tile in registers for all verify
rows. At a window boundary it fits and quantizes the resident tile in parallel
and continues from the rounded state without a global reload. Snapshots still
copy the compact state *after* the selected row and any associated commit.
The format, window and rank did not change. Capture and replay require no
device allocation or host synchronization in the state walk.

Paired RX 6800 measurements (gfx1030, `-O3`), milliseconds per graph replay
of 30 distinct layers × 40 value heads. Each graph contains only the 30 state
dispatches, with the same seeded normalized Q/K, values, decay and share, and
no snapshots. Initial state is restored outside the HIP-event interval; the
native arm starts from the materialized version of the same compact state.
Each value is the median of 13 samples after four warmups, alternating arm
order. Native runs the pinned upstream `gdn_state_reg_kernel<4>` (four
1024-thread blocks per head), extracted without linking the engine binary.
W=12, rank=4. Steady starts with five journal rows; the commit case starts
with `12 - n` rows, so every layer commits on the final token.

| Shape / phase | Previous compact | Tiled compact | Upstream FP32 |
| --- | ---: | ---: | ---: |
| n=1, steady | 0.498 | 0.467 | 0.290 |
| n=1, commit | 66.245 | 4.478 | 0.294 |
| n=4, steady | 1.597 | 0.842 | 0.495 |
| n=4, commit | 66.739 | 4.570 | 0.498 |

The four-token commit is 14.6× faster than the previous compact kernel; the
steady walk is 1.9× faster. For an illustrative period of three four-token
calls with one commit, summing these phase medians gives 69.933 → 6.254 ms
compact vs 1.488 ms native: about 93% of the excess is removed, but the result
does **not** match native. This is a fixed-input state-kernel microbenchmark,
not a rerun of the model ledger; neither end-to-end speedup nor native parity
is established. The previous kernel is from revision `63b7e74`; measurements
were repeated against the current tiled kernel on the same RX 6800.

After the synchronization audit, the same fixed-input harness was rerun on
the RX 6800. The final implementation adds a block barrier for degenerate
factor publication and makes the norm reduction respect wave width; neither
is claimed as a speed optimization. The K-036 column is the earlier paired
sample above, not a simultaneous arm of this rerun. Milliseconds per 30-layer
graph replay, with medians of 13 samples after four warmups:

| Shape / phase | 63b7e74 (rerun) | K-036 (earlier) | final (rerun) | native FP32 (rerun) |
| --- | ---: | ---: | ---: | ---: |
| n=1 steady | 0.497760 | 0.467 | 0.466320 | 0.288280 |
| n=1 commit | 66.082855 | 4.478 | 4.477246 | 0.292800 |
| n=4 steady | 1.597162 | 0.842 | 0.841081 | 0.492400 |
| n=4 commit | 67.054337 | 4.570 | 4.572926 | 0.496321 |
| four-step period, 2 steady + 1 commit (sum) | 70.248661 | 6.254 | 6.255088 | 1.481121 |

Residual quantization and rank-four updates already use all 1024 threads;
the steady path already uses vectorized residual loads. No additional speedup
was retained without a controlled faster A/B result. These phase sums are not
an independently measured end-to-end four-step workload.

All 23 LeapQuant CTests passed. The 40-row GPU comparison measured output
relative L2 0.001002 and final state relative L2 0.001941. The four-row verify
regression replays a HIP graph twice with sparse snaps bracketing the W=12
boundary; maximum output and snapshot-state relative L2 were 0.001192 and
0.001852, respectively (both below 0.0025).

## Single-pass boundary fitting and tiled prefill conversion

Decode commits and FP32-to-compact prefill conversion now use the same
register-tiled encoder. Each of the four factors projects onto the largest
remaining residual row and deflates the tile once. Commit still rounds to the
stored compact representation before another token consumes the tile, but
skips reconstructing the tile at kernel exit. Materialization uses the same
boundary and journal reader as decode. The stored format, window size, and
one-layer FP32 scratch allocation are unchanged (2.5 MiB for 40 heads).

On the RX 6800, with 30 layers × 40 heads and the fixed-input decode protocol
above, the paired graph-replay medians were:

| Shape / phase | Previous compact (ms) | New compact (ms) | Upstream FP32 (ms) |
| --- | ---: | ---: | ---: |
| n=1 steady | 0.468800 | 0.467440 | 0.293960 |
| n=1 commit | 5.111481 | 1.513040 | 0.294560 |
| n=4 steady | 0.841080 | 0.841360 | 0.499560 |
| n=4 commit | 5.214361 | 1.606081 | 0.500120 |
| n=1, 11 steady + 1 commit (mean of medians) | 0.855690 | 0.554573 | 0.294010 |
| n=4, 2 steady + 1 commit (mean of medians) | 2.298840 | 1.096267 | 0.499747 |

Steady medians still use a fixed five-row journal; the amortized rows are
estimates, not measurements across every journal length. At `n=4` the commit
was 3.25× faster than the paired previous compact arm, but compact still loses
to native in both phases.

A separate prefill microbenchmark passed 16 × 1024 rows through the upstream
state kernel at the same layer/head shape. It alternated two fixed seeded
input chunks, started with zero state, and measured three samples per arm in
forward/reverse order. Both compact arms used one FP32 layer scratch buffer
and bracketed each native state call with a decode/encode pair. Median GPU
time was **1663.554 ms previous compact, 1434.116 ms new compact, and
1412.161 ms native**. This removed 229.438 ms of the measured compact overhead,
leaving 21.954 ms. These timings cover GDN state and conversion only, not the
model's full prefill. The scoreboard's all-experts-cached configuration takes
upstream's chunk-major `Engine::read` branch, where all 30 layer states are
live between chunks; with one layer of scratch, the compact path still does
480 encodes rather than 30.

All 23 LeapQuant CTests passed. The 40-row GPU test measured output/state
relative L2 of 0.00114912/0.00211197; the sparse graph snapshot test peaked at
0.00117322/0.00202966. Two FP32 prefill chunks followed by compact decode
measured output relative L2 of 0.00189892; save/restore then produced
bit-identical continuation output and packed state. No new `strata-poly`
was linked, so model throughput, product token parity, and whole-process
VRAM were not remeasured.

## Current GPU format: LQV8HEAD

The GPU codec uses a 16-token window. At the boundary, four CTAs per head
independently encode 32 output rows each. Each slice computes Eq.7 key-row
smoothing, `C_i = sqrt(mean_j(abs(R_ij)) + 1e-12)`, and quantizes adjacent keys
in groups of four. The four latest updates are kept as outer-product factors;
older updates are folded into signed nine-bit residuals. The additional
sign plane costs 2,048 bytes per head and leaves the 16-byte low-byte tile
aligned. Pending keys and value deltas are FP16. The boundary token uses
its original FP32 key and delta because it never enters the journal. FP32
prefill conversion uses a head-wide factor fit and the same slice-local
smoothing geometry.

The packed state is **39,504 bytes/head** versus 65,536 bytes/head FP32,
saving 23.83 MiB per 30-layer × 32-head copy, or 95.33 MiB across four copies.
After 5.06 MiB of shared FP32 + WY scratch, the calculated saving is **90.27
MiB** at the four-copy Sage geometry (112.84 MiB for four 40-head copies). Scratch does not grow with prompt
length. This is an allocation-size calculation, not measured process VRAM.
Older GPU checkpoints are incompatible with the new state layout and size.
New checkpoints preserve the packed state and resume without decoding it.

The 128-CTA Sage decode kernel writes disjoint slices in both steady and
boundary steps. The last arriving CTA normalizes the output and publishes
head-wide metadata; no CTA waits on another. Q/K normalization and gates
share one preparation launch. The default 16-token window has a lighter
preparation kernel; shorter windows retain recovery for a full journal on
entry. Verification also prepares Q/K and gates in one launch and still
writes the requested snapshots before, at, and after a commit. Commits write
groups of four code bytes together without changing their representation.
The 40-token gate is 0.00055 output / 0.00085 state; verification and
continuation gates remain 0.001002 / 0.001942.

| Fixed-input accuracy check | Output rel-L2 | State rel-L2 |
| --- | ---: | ---: |
| 40-token compact decode | 0.000531660 | 0.000815359 |
| Captured n=4 verify (worst measured snapshot) | 0.000671093 | 0.000960173 |
| Captured n=8 verify (worst measured snapshot) | 0.000699272 | 0.001005380 |
| Two 20-row GPU WY prefills, then compact decode | 0.000979070 | 0.001280950 |
| Captured WY vs sequential FP32 | 5.01e-7 | 6.72e-7 |

The continuation test starts from a nonzero compact seed. The second GPU
prefill consumes the first GPU prefill's compact boundary without a host
state upload. After compact decode, SAVE/RESTORE must reproduce both the
continued output and packed state bit for bit.

Prefill uses FP32 C=64 WY: register-tiled Gram products, incoming-state
projections, two wave-local triangular half-solves, and tiled state carry.
The Q/K Gram products are shared across value heads that use the same
Q/K head; decay and beta remain per value head. The solver uses products of decay intervals, not a division of decay prefixes, so
underflow to zero correctly resets incoming state. The coefficient workspace
holds four chunks and is reused every 256 rows. State stays FP32 through
the whole engine block and is encoded once at its end.

### RX 6800 LQV8HEAD fixed-input timings

Paired GPU-event medians on gfx1030, `-O3`, for 30 distinct recurrent layers
and 16 Q/K heads. Native uses the existing upstream HIP object; K-019 uses
the C=32 LQV8HEAD implementation. Each arm uses the same fixed inputs and
initial state. Prefill repeats a prepared 1,024-row input block, starting
from zero state. It times recurrence only plus materialize/encode in both
compact arms; the median is of three samples after two warmups. Neither
prefill nor decode includes projections or the rest of the model.

| Value heads | Prompt rows | Native FP32 (ms) | K-019 C=32 (ms) | C=64 (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 16,384 | 930.894 | 919.649 | 700.504 |
| 32 | 65,536 | 3,765.741 | 3,685.354 | 2,844.386 |
| 40 | 16,384 | 1,082.050 | 976.743 | 811.070 |
| 40 | 65,536 | 4,366.839 | 3,920.666 | 3,263.400 |

The 32-head 64K recurrence is **0.921 s faster than native** and **0.841 s
faster than C=32**. It did not meet the 1.5–2.0 s target. No product binary
was relinked; these measurements are not end-to-end prefill or decode
results, and do not measure process VRAM or token parity.

Decode restores the seed before each sample; native starts from the
materialized compact seed. Steady starts with five pending rows; boundary
calls commit on the final row. W16 actually replays all 16 consecutive
one-row phases and divides the measured time by 16. Times are medians of
13 samples after three warmups. The full GDN figures below include Q/K
normalization and gate preparation.

| Value heads | Rows | Phase | Native (ms) | K-019 (ms) | Current (ms) |
| ---: | ---: | --- | ---: | ---: | ---: |
| 32 | 1 | steady | 0.577838 | 0.407799 | 0.354400 |
| 32 | 1 | commit | 0.581078 | 0.959357 | 0.645519 |
| 32 | 1 | W16 | 0.556459 | 0.429702 | 0.360199 |
| 32 | 4 | steady | 0.740319 | 0.920199 | 0.822958 |
| 32 | 4 | commit | 0.740559 | 1.864276 | 1.632436 |
| 32 | 8 | steady | 0.992238 | 1.302837 | 1.186798 |
| 32 | 8 | commit | 0.992598 | 2.064396 | 1.847116 |
| 40 | 1 | steady | 0.649319 | 0.434240 | 0.369279 |
| 40 | 1 | commit | 0.651919 | 1.044158 | 0.702879 |
| 40 | 1 | W16 | 0.584816 | 0.458262 | 0.377164 |
| 40 | 4 | steady | 0.868159 | 1.043958 | 0.846598 |
| 40 | 4 | commit | 0.860159 | 1.946716 | 1.652076 |
| 40 | 8 | steady | 1.217438 | 1.314397 | 1.198957 |
| 40 | 8 | commit | 1.219038 | 2.166875 | 1.867557 |

Using prepared Q/K and gates, the state-plus-output phase alone took:

| Value heads | Rows | Phase | Native (ms) | K-019 (ms) | Current (ms) |
| ---: | ---: | --- | ---: | ---: | ---: |
| 32 | 1 | steady | 0.354479 | 0.292159 | 0.236680 |
| 32 | 1 | commit | 0.361839 | 0.841478 | 0.528399 |
| 32 | 1 | W16 | 0.334177 | 0.313297 | 0.243445 |
| 32 | 4 | steady | 0.512279 | 0.691599 | 0.685079 |
| 32 | 4 | commit | 0.518479 | 1.625077 | 1.497077 |
| 32 | 8 | steady | 0.764439 | 1.071638 | 1.045878 |
| 32 | 8 | commit | 0.765478 | 1.843156 | 1.703157 |
| 40 | 1 | steady | 0.382159 | 0.315160 | 0.251159 |
| 40 | 1 | commit | 0.388079 | 0.932718 | 0.588199 |
| 40 | 1 | W16 | 0.359319 | 0.340504 | 0.259149 |
| 40 | 4 | steady | 0.552799 | 0.722279 | 0.690439 |
| 40 | 4 | commit | 0.555678 | 1.709996 | 1.511357 |
| 40 | 8 | steady | 0.962478 | 1.084518 | 1.055958 |
| 40 | 8 | commit | 0.965158 | 1.924836 | 1.721797 |

At the 32-head Sage shape, W16 decode reached **0.243 ms** for state plus
output and **0.360 ms** for full GDN, versus 0.313/0.430 ms on K-019 and
0.334/0.556 ms native (**1.54×** faster than native for full GDN). The
separate steady and boundary phases were 0.237 and 0.528 ms, just above the
0.23 and 0.50 ms targets. Full verify improved against K-019 at both widths;
committing remains materially slower than native. All 23 LeapQuant CTests
passed, including HIP graph replay, snapshots, rollback, SAVE/RESTORE,
FP16-scale underflow, and corrupt-slot handling.

The gfx1030 feature object reports these resource counts (logical VGPRs):

| Kernel | LDS (bytes) | VGPRs | Private bytes/thread |
| --- | ---: | ---: | ---: |
| Default-window decode preparation | 288 | 20 | 0 |
| Single-row decode, journal commit and output norm | 6,016 | 80 | 0 |
| Sequential verify state and snapshots | 32,032 | 111 | 0 |
| FP32-to-compact encode | 23,584 | 102 | 0 |
| C=64 grouped Gram coefficients | 12,928 | 66 | 0 |
| C=64 state and readout (full tiles) | 32,768 | 128 | 0 |
| C=64 state and readout (partial tail) | 32,768 | 120 | 0 |

The skinny decoder stays under 8 KiB LDS with no spills, but exceeds the
72-VGPR target.

## Prior format: LQV7HEAD

### RX 6800 fixed-input timings

These are HIP-event medians on gfx1030 with `-O3` and 30 distinct layers.
Both arms start each graph from the same recurrent state: the native arm
starts from the materialized compact seed. The isolated decode phases include
output normalization but not Q/K or gate preparation. Steady starts with
five pending rows; commit retires the journal on the final row. Values are
medians of 13 samples after three warmups.

| Value heads | Rows | Native steady / commit (ms) | Compact steady / commit (ms) |
| --- | ---: | ---: | ---: |
| 32 | 1 | 0.343 / 0.343 | 0.288 / 0.781 |
| 32 | 4 | 0.492 / 0.492 | 0.691 / 1.507 |
| 32 | 8 | 0.687 / 0.687 | 1.070 / 1.717 |
| 40 | 1 | 0.377 / 0.376 | 0.311 / 0.841 |
| 40 | 4 | 0.544 / 0.543 | 0.695 / 1.552 |
| 40 | 8 | 0.961 / 0.958 | 1.077 / 1.761 |

Amortized timings below replay **all 16 consecutive journal phases**, with
one boundary, and divide total elapsed time by 16. The state-only protocol
uses prepared inputs; full GDN also times Q/K normalization and gate
preparation in both arms. Neither protocol runs the surrounding model.

| Value heads | Native state + output (ms) | Compact state + output (ms) | Native full GDN (ms) | Compact full GDN (ms) |
| --- | ---: | ---: | ---: | ---: |
| 32 | 0.334 | **0.311** | 0.560 | **0.433** |
| 40 | 0.358 | **0.332** | 0.598 | **0.459** |

W=24 with eight-key scale groups passed the fidelity test but took 0.335 ms
versus 0.334 ms native over its full state-only window, so W=16 was retained.
The tested W=32 sliced layout narrowed the VRAM margin and the head-wide
W=32 candidate was slower than native throughout its journal.

The gfx1030 code object reports logical VGPRs before allocation rounding:

| Kernel | LDS (bytes) | VGPRs | Private bytes/thread |
| --- | ---: | ---: | ---: |
| Skinny state, publication, boundary commit and output norm | 6,024 | 64 | 0 |
| Q/K and gate preparation / exceptional head repair | 21,824 | 114 | 0 |
| FP32-to-compact upgrade | 21,536 | 111 | 0 |
| WY coefficients | 37,888 | 36 | 0 |
| WY state and readout | 62,976 | 58 | 0 |

Prefill replays fixed prepared inputs from zero state in 1,024-row engine
blocks, using three samples after two warmups. Both arms exclude normalization
and preparation; the compact arm includes materialize and encode for each
block and layer.

| Value heads | Prompt rows | Native FP32 (ms) | Compact WY (ms) |
| --- | ---: | ---: | ---: |
| 32 | 16,384 | 922.806 | 898.409 |
| 32 | 65,536 | 3,718.174 | 3,592.631 |
| 40 | 16,384 | 1,069.571 | 954.613 |
| 40 | 65,536 | 4,304.205 | 3,826.535 |

The integrated candidate reduces isolated GDN prefill time by 2.6–3.4% at
Sage's 32-head shape and 10.7–11.1% at 40 heads. The feature target and
tests were rebuilt without relinking the product. End-to-end prefill, decode
throughput, VRAM and logits KL were not remeasured.

## Four-iteration boundary refinement (prior format)

The single-pass encoder above replaced the previous four alternating power
iterations by a single projection of the maximum-norm row. Restoring four
iterations on the resident residual tile recovers the 40-row reference gate:
output relative L2 **0.00099867** and final-state relative L2 **0.00194147**.
The test now enforces the respective 0.001002 and 0.001942 limits. This is a
numerical comparison, not proof of product token parity.

A paired fixed-input 30-layer × 40-head RX 6800 graph replay using the protocol
above produced the following medians (ms); the 63b7e74 and native columns are
paired with the refined kernel, while the K-004 values are the earlier sample:

| Shape / phase | 63b7e74 | K-004 earlier | refined | native |
| --- | ---: | ---: | ---: | ---: |
| n=1 steady | 0.500920 | 0.467440 | 0.468480 | 0.290200 |
| n=1 commit | 66.176865 | 1.513040 | 9.618677 | 0.296960 |
| n=4 steady | 1.603160 | 0.841360 | 0.841480 | 0.496720 |
| n=4 commit | 67.351585 | 1.606081 | 9.713838 | 0.500080 |
| n=1 amortized (11 steady + 1 commit) | 5.973915 | 0.554573 | 1.230163 | 0.290763 |
| n=4 amortized (2 steady + 1 commit) | 23.519302 | 1.096267 | 3.798933 | 0.497840 |

Amortized figures are estimates from phase medians, not measured workloads.
The refined prefill timing and product token parity have not been measured;
the earlier 16K prefill figures above do not apply to the refined encoder.

### Wave-reduced transpose refinement

The four-iteration fit now reduces transpose products across rows within each
wave before combining wave partials, instead of synchronizing the whole block
for every column. On the same fixed-input 30-layer × 40-head graph protocol,
the following are paired RX 6800 medians in milliseconds (13 samples after
four warmups). The K-004 values are the earlier, separately paired sample.

| Shape / phase | 63b7e74 | K-004 earlier | wave-reduced | native |
| --- | ---: | ---: | ---: | ---: |
| n=1 steady | 0.498840 | 0.467440 | 0.467881 | 0.289400 |
| n=1 commit | 66.008308 | 1.513040 | 4.943122 | 0.294880 |
| n=4 steady | 1.599480 | 0.841360 | 0.841640 | 0.493520 |
| n=4 commit | 67.225075 | 1.606081 | 5.032882 | 0.497561 |
| n=1 amortized, 11 steady + 1 commit | 5.957129 | 0.554573 | 0.840818 | 0.289857 |
| n=4 amortized, 2 steady + 1 commit | 23.474678 | 1.096267 | 2.238721 | 0.494867 |

Amortized values are calculated from phase medians, not measured workloads.
Output/state relative L2 were 0.000998663 / 0.00194152; 23/23 LeapQuant
CTests passed. This improves the previous 9.714 ms n=4 refined commit, but
remains slower than the earlier K-042 4.573 ms result. Replacing the serial
normalization reduction with a wave reduction exceeded the strict output gate
(0.0010021) and was not retained. No product parity claim is made.

A separate isolated 16K prefill sample used constant fixed input, 16 chunks
of 1024 rows and 30 layers × 40 heads, alternating order after one warmup;
the median of three GPU-event samples was 1409.136353 ms compact versus
1350.362793 ms native. This sample predates the final normalization-barrier
optimization and used different inputs from the earlier seeded 16K sample;
it cannot be compared directly to that sample's K-004 and previous results.

## 16K GEN128 live profile (RX 6800, image `2ff3f2c5`)

Under the GPU lock, `rocprofv3 --kernel-trace --stats --hip-runtime-trace
--memory-copy-trace` captured both arms of the K-010 protocol. The steady
request is delimited by the last two `DONE` records in each log, aligned to
`CLOCK_MONOTONIC` at process launch. Raw logs, CSVs and graph databases are
in `/tmp/polystrata_leap_prof/`. The interval includes the one-row reused
prefill; engine decode times exclude it. Dispatch and HIP API sums are not
wall-clock components and can overlap.

| GEN128 measurement | `none_rtrim` | `leap_only` |
| --- | ---: | ---: |
| K-010 unprofiled decode (ms) | 687.9 | 856.0 |
| Profiled decode (ms) | 975.8 | 1009.9 |
| Profiled drafts accepted / offered | 101 / 106 | 103 / 108 |
| Profiled total GPU kernel time (ms) | 640.321711 | 682.825895 |
| Recurrent state kernel time (ms) | 13.834495 | 73.771208 |
| Recurrent norm, gates, output kernels (ms) | 6.206369 | 5.661204 |
| Memory copy sum (ms) | 5.057327 | 3.254202 |
| Graph launches / already-launched graph IDs | 3123 / 3122 | 2883 / 2762 |
| HIP graph launch API sum (ms) | 168.640280 | 127.403613 |
| HIP graph instantiations / API sum (ms) | 1 / 9.878491 | 121 / 78.303056 |

Recurrent state dispatches by width (from the immediately preceding GDN
normalization grid). The compact state kernel's duration separates into
steady (8.88–37.56 µs) and inferred commit (174.64–188.24 µs) clusters;
there are no dispatches between them. The codec is fused, so these are
whole state dispatch times, not an instrumented commit-only interval.

| Width | Native state count / ms | Compact steady count / ms | Compact commit count / ms |
| --- | ---: | ---: | ---: |
| 1 | 52 / 0.384240 | 55 / 0.638201 | 0 / 0 |
| 3 | 30 / 0.394881 | 30 / 0.783880 | 0 / 0 |
| 5 | 780 / 13.055374 | 330 / 10.893367 | 240 / 42.900030 |
| 7 | 0 / 0 | 60 / 2.155361 | 90 / 16.400369 |
| Total | 862 / 13.834495 | 475 / 14.470809 | 330 / 59.300399 |

Widths 6 and 8 did not occur in this traced request. The width-7 compact
path runs once per GDN layer in each of five graph-backed calls. Its new
layer-graph shape accounts for the 120 extra captures; the two arms each
had two whole-model graph launches, one with a previously launched ID.
There is no evidence of a width-7 compact fallback. Both arms emitted the
same 128 tokens as K-010's `none`; READY VRAM was 90.043 MiB lower with
Leap, and sampled peak was 87.949 MiB lower. The instrumented gap is
34.1 ms, not the unprofiled 168.1 ms. The unprofiled runs also differed in
draft acceptance (111/116 vs 106/112) and expert work; the profile identifies
where time went, but does not support an exact additive attribution of the
original wall-clock gap.

### Bit-exact commit speedup

The commit's transpose reduction now stores groups of four wave partials
contiguously, using a swizzled column index to avoid writer bank conflicts.
The reduction loads four partials at once but adds them in the original
order. The bank format (41,024 bytes/head), W=12, rank and scratch allocation
are unchanged; no graph node was added. The previous and revised kernels
produced byte-identical compact state and output in every paired decode case.

Fixed-input RX 6800 medians (ms), `-O3`, 30 distinct layers × 40 value heads,
one state-only HIP graph per arm, four warmups and 13 timed replays in
alternating arm order. Each call restores the same seeded state outside the
event interval. Native starts from the same materialized state. Steady starts
with `min(5, 11 - n)` pending rows; commit starts with `12 - n` rows and
commits on the last row. Amortized is a phase-weighted estimate
(`(12 - n) / 12` steady, `n / 12` commit), not a whole-model measurement.

| Shape / phase | Previous compact | Revised compact | Native FP32 |
| --- | ---: | ---: | ---: |
| n=1 steady | 0.470079 | 0.469598 | 0.267200 |
| n=1 commit | 4.944870 | 4.247191 | 0.277880 |
| n=1 amortized | 0.842978 | 0.784397 | 0.268090 |
| n=4 steady | 0.841318 | 0.841359 | 0.432999 |
| n=4 commit | 5.033790 | 4.332351 | 0.433759 |
| n=4 amortized | 2.238809 | 2.005023 | 0.433252 |
| n=8 steady | 0.954678 | 0.948758 | 0.841279 |
| n=8 commit | 5.178229 | 4.479711 | 0.841998 |
| n=8 amortized | 3.770379 | 3.302727 | 0.841758 |
| Isolated 16K prefill | 1131.070435 | 1134.537109 | 1069.206055 |

Prefill uses 16 × 1024 rows, the same native state loop across all arms,
and one shared FP32 layer scratch buffer with a materialize/encode pair
per layer and chunk in each compact arm. Input tiles are fixed and repeated,
initial states are zero, and times are medians of three samples after a
warmup, in alternating order. No prefill speedup was observed.

The 40-step reference remains at output/state relative L2
**0.000998663 / 0.00194152**. All 23 LeapQuant CTests passed, including the
FP16 scale underflow case, four- and eight-row graph snapshots around a
commit, and two prefill chunks followed by bit-identical save/restore
continuation. Commit is 13–14% faster across widths, but compact still loses
to native in all measured phases. No product binary was relinked here;
post-change 16K and 64K throughput, token parity and process VRAM have not
been measured.
