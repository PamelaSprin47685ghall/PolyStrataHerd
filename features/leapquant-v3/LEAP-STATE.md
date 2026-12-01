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
