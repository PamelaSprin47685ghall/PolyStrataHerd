# SAW short-fixture triage: isolate V precision

This is a diagnostic design and independent reference, not a new serving
profile or a GPU quality result. Keep the short/context gates unchanged.
The already tested profiles both stored K and V in S4; "K-only rotation"
means V was **not rotated**, not that V remained native Q8.

## Matching the pinned code

Audited upstream commit `d62dfacbe185dfbb447e79c5fb1091ae189afc64`:

- `engine/src/poly/qwen35.cpp`, `Qwen35::attn_store`, takes native-domain
  V from `lin_pair(..., kraw_, v_, ...)`; K separately receives head
  norm/RoPE. Short resident Q8 stores V with
  `strata::poly::store_q8(v_, B.v_codes, B.v_scales, n_kv_*head_dim_,
  pos, rows, st_, kv_rs_)`.
- `engine/src/poly/kernels.cu`, `store_q8_kernel`, writes one scale per
  **32 channels**. It rounds FP32 `amax/127` to FP16 for storage, but
  codes are `clamp(rintf(x * (1/d)), -127, 127)` using the FP32
  reciprocal of the *pre-rounded* scale. Native short attention reads
  `float(code) * half_to_float(stored_scale)` in FP32 (`Kvq8` contract
  in `engine/include/strata/poly/kernels.hpp`). Reuse the existing
  encoder instead of approximating it with the separate
  `strata::kernels::kv_append_q8` (64-value group, stored-scale
  quantizer).
- Default staged `attend_batch` on HIP feeds GEMM with FP16
  dequantized cache rows and rounded query/weight operands. Explicit
  `STRATA_HIP_PREFILL_FP32` can change this. The initial witness strips
  inherited `STRATA_` flags. Even a Q8 layout- and codec-matched V path
  in the SAW CTA is not expected to equal native logits bitwise:
  K is still S4 and softmax/floating accumulation differs.

## Bounded same-CTA ablation

Proposed host launch shape (implementation can reuse existing span
validation and one-CTA worker body):

```cpp
hipError_t attend_span_s4_q8_v(
    const float* queries, const saw::gpu::ConstRows* saw_keys_by_head,
    const saw::diagnostic::PolyQ8ValueHead* q8_values_by_head,
    size_t kv_heads, size_t query_heads, size_t start, size_t tokens,
    float* output, saw::gpu::Status* statuses, hipStream_t stream);
```

Use a distinct fixed owner profile and stderr attestation. Reuse the
upstream V writer on the same stream with separate hybrid-owned backing:
`store_q8(v_, codes, scales, 512, pos, n, st_, 512)`. For head `h` the
descriptor bases are `codes + h*256` and `scales + h*8`, with strides
512 and 16 respectively. One writer only; do not also invoke native
`attn_store` or treat this as proof of area saved in the allocator. Keep
the variant immutable after the first append. A scalar-first diagnostic
can launch one CTA per token/head exactly as the current private owner.

For each token/head CTA, keep existing Hadamard16 query, S4 unpack/read,
score reduction multiplied by `stored_scale(K) / 16`, streaming
softmax, and visibility `row < start+t+1`, with `h=qh/(qh_count/kvh_count)`.
Factor the **single** existing GPU attention body over a value-lane
loader or templatize only its per-row V branch. Keep S4's current
arithmetic expression intact to preserve the already verified scalar/
span parity. The hybrid branch uses `load_poly_q8_value` in
`saw/value_precision_hip.hpp`, checks its validity with the same block
reduction and accumulates native-domain V as `acc*carry + weight*v`.
No inverse WHT for Q8 V. The implemented `gpu::attend_span_s4_q8_v`
uses this shared CTA. The alternate dense FP16 reader remains a
compile-tested helper rather than a separate CTA specialization.

Keep status fail-closed: validate host descriptors before launch
(row/head counts, positive strides at least 256 and 8, aligned pointers,
valid prefix and safe extent arithmetic), then reject reserved code
-128 or negative/nonfinite scale in visible rows. Zero scale is
legitimate, including with nonzero codes on tiny inputs due to how
upstream writes codes. Check writer launch status and stream completion;
reject nonfinite input before the upstream quantizer (which otherwise
may not expose it) with `gpu::validate_finite_rows(v_, n, 512, status,
stream)`. Fence and inspect every status before enqueueing the writer,
and publish no logits after an async failure.
Never read a future V row. If Q8 improves the short fixture, compare
again against independent frozen task prompts before inferring a
general fix. If it does not, perform same-CTA raw-V and Q8-K controls
before selecting finer K grouping or a new rotation convention.

## Independent tests

`saw/value_precision_diagnostic.hpp` holds the FP64 same-S4-K oracle
with exact projected V or predecoded Q8 V, plus the pinned Q8 reader.
It does not write the Q8 format; actual diagnosis must use the pinned
GPU writer. Unit tests check weighted unequal logits, exact V payloads,
inclusive self, missing/invalid visible rows, masked malformed future
row, strictly monotone positions, shard split invariance, 16:2 GQA
boundary, and 32-value Q8 block boundary, subnormal and zero scale,
reserved code and non-finite scale.

```sh
c++ -std=c++17 -Wall -Wextra -Werror -Ifeatures/saw-int4/include \
  features/saw-int4/src/{codec,attention}.cpp \
  features/saw-int4/tests/value_precision_diagnostic_test.cpp \
  -o /tmp/herd-saw-v-test && /tmp/herd-saw-v-test
```

## Private integration

The dedicated logits executable can opt into this ablation via the
witness runner's `--q8-v` flag, mutually exclusive with `--rotate-v`.
The harness requires candidate-only `P1_SAW_PROFILE q8_v=1`, exact
exit/ID/row-size receipts, full read/write coverage, and the unchanged
KL and top-1 thresholds. This process has its own fixed, per-layer value
backing. It only calls the pinned Q8 writer for that backing's V projection;
the original attention cache dispatch stays blocked. GPU validation checks
the raw V finite before encoding and the visible packed V code/scale validity
as the same CTA consumes it; the failure does not publish an attention row.


On gfx1030, the existing SAW HIP test (including previous S4
scalar/span bitwise parity) passed with an additional strided 2-KV-head,
6-query-head differential against the CPU oracle. It covered staggered
causal span starts, scale and code corruption isolated to causally visible
physical heads, zero/subnormal scales, buffer overlap and malformed
strides/extent, and finite-input validation of NaN/infinity in different
rows. This unit does not load the Sage model or validate the native writer
integrated into the private owner.

### jykj full-model ablation receipt

Private v3 build SHA-256
`8645463b10cb0eac6247feb8c10083a444994ffc8572d09e7d4636f5113dc801`.
Both processes in each fixture exited zero; every arm produced exactly 33
rows, every saved Q8 control was byte-identical to the earlier same-fixture
control, and each candidate logged 340 complete read/write pairs.

| Frozen fixture | Mean KL | Max KL | Top-1 | Technical gate |
|---|---:|---:|---:|---|
| Short Fenwick | 0.00579435 | 0.11939036 | 33/33 | Fail: max KL |
| Independent garden | 0.01255075 | 0.03617620 | 31/33 | Fail: mean KL, top-1 |
| Staged Fenwick | 0.00163660 | 0.03033062 | 33/33 | Pass |

Higher V precision helped, but it does not resolve all errors or isolate
remaining key error from every numerical difference in the attention
reduction. Keep Q8 live. The next distinct profile holds native Q8 V fixed
and changes only K scale granularity; [P1-K-FINE.md](P1-K-FINE.md) defines it.

## Q8/Q8 exactness control for the attention route

`gpu::attend_span_q8_q8` reuses the diagnostic CTA's causal/GQA
routing, reduction tree, and online softmax but consumes unrotated Q
and real resident Q8_0 descriptors for both K and V. The query is
still the model's post-RoPE FP32 query; "unrotated" means there is no
additional Hadamard rotation. Each Q8_0 K channel dequantizes using its
own 32-channel scale **before** the product and shared reduction;
the resulting score is still scaled by 1/16. The values remain in
native layout. `PolyQ8Head` aliases the earlier descriptor name.

The existing gfx1030 HIP test passed a separate synthetic FP64
two-pass reference for this control, including unequal row/head scores,
strided per-head descriptors, zero/subnormal scales, nonfinite Q,
causally invisible corrupt K/V, and malformed shape rejection.
Bitwise S4 scalar/span tests and mixed precision oracle tests still
pass. This isolates the model's attention read/kernel path from
low-bit K representation; it neither proves native-kernel equivalence
on real full-model logits nor establishes an optimization.

### Same-format attention control

The next ablation (`--q8-kv`) writes both post-RoPE K and projected V
using the pinned Q8_0 writer into distinct per-layer device backings.
No Hadamard rotation is applied. The alternate diagnostic attention
uses its own reductions and online softmax, still causal and grouped.
This is a numerical-route control, not a compression result.

On the actual gfx1030, the original-query Q8/Q8 GPU differential passed
against independent FP64; S4 bitwise scalar/span parity still passed.
Private Sage relink v5 SHA-256
`85874aca62931afd187e0bef810761e549ca01300d7d4f56531b02828fb2e97d`
produced complete 33-row/all-layer receipts in all three tests. As before,
each run's native Q8 control was byte-identical to that fixture's earlier
control. None of the diagnostic Q8 outputs were byte-identical to native.

| Frozen fixture | Mean KL | Max KL | Top-1 | Technical gate |
|---|---:|---:|---:|---|
| Short Fenwick | 0.00159210 | 0.02961346 | 31/33 | Fail: top-1 |
| Independent garden | 0.00883231 | 0.05388975 | 32/33 | Pass |
| Staged Fenwick | 0.00046390 | 0.00590701 | 33/33 | Pass |

This does not identify a specific faulty operation. It establishes model
sensitivity to the alternative attention route even without lowering
cache precision. The pinned short path has separate score, max/sum
softmax, and value-reduction kernels; the diagnostic uses a streaming
recurrence, and native staged HIP can use FP16 GEMM inputs. Next compare
both paths at the **same pre-gate layer boundary** on identical Q/K/V
and native-packed bytes, reporting direct tensor error before inferring
MoE routing or tuning the quantizer.

### Shared-input pre-gate tensor witness

The dedicated `--q8-tensor` mode runs both readers sequentially on the
same post-RoPE Q and pinned-Q8-packed K/V, on the original compute stream.
Each candidate then consumes only the native reader output before the
unchanged gate/projection. No raw tensor is written to the receipt.
Private v6 SHA-256
`bba1d93ecd86e06603d2a3fb5a8d0279b15bba7893b5fc55913861fa7c86a7fe`:

| Fixture | Pre-gate elements | Max absolute difference | Largest per-span RMS | Native-way logits |
|---|---:|---:|---:|---|
| Short Fenwick | 2,129,920 | 8.5831e-6 | 3.8303e-7 | 33 rows, byte-identical |
| Independent garden | 2,498,560 | 1.0490e-5 | 3.7006e-7 | 33 rows, byte-identical |
| Staged Fenwick | 3,686,400 | 0.0149250 | 0.0003484 | 33 rows, byte-identical |

Each run includes 340 matched spans. The staged maximum is layer 11,
position zero, 57 rows; short and garden maxima were layer 31. The
FP64 oracle agrees with the experimental GPU implementation of its own
math, not with the pinned native accumulation path. The result validates
the native reader adapter in this profile and localizes measured error
before any gate/projection. It is not itself a codec or production pass.

A separate next profile, `--g64-native`, holds V in pinned native Q8,
decodes packed G64 K back to native-domain FP16 in bounded scratch, and
uses native attention for logits. Because it adds temporary decoded
storage and reuses control kernels, it is a correctness ablation only,
not a capacity or speed result.
