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
