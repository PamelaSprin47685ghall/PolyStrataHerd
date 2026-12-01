# Pinned Qwen35 pre-gate observation (private, not installed)

The boundary is precise on the admitted path at the pinned upstream
`d62dfacbe185dfbb447e79c5fb1091ae189afc64`. In
`engine/src/poly/qwen35.cpp`, `Qwen35::attn` has this order:

1. Project Q/gates to `qg_` and normalize/apply RoPE into `q_`.
2. Call original `attn_store` once. Its non-recorded, non-ring Q8 branch
   queues the stores to `B.k_codes/k_scales/v_codes/v_scales` on `st_`.
3. Queue the original native reader with `out=att_`, D256,
   16 Q / two KV heads and scale `1/sqrt(256)=1/16`. With
   `fattn_/fdec_`, graph and alternate environment dispatch excluded,
   `runtime.hpp` pins `n<32` to short `attend` and `n>=32` to staged
   `attend_batch`. The latter's default gathers Q to fp16, dequantizes
   native Q8 into fp16 work and does FP32 accumulation. Do not identify
   the fp16 source/work rounding with the FP64 synthetic oracle.
   Short is the direct Q8 producer/reader layout in `kernels.cu`,
   with optional `STRATA_HIP_SPLIT_ATTEND` excluded, not a claim
   that short and staged have identical intermediate rounding.
4. Call `strata::poly::mul_sigmoid(att_,qg_+256,256,n*16,512,false,st_)`.
   This wrapper queues the in-place gating kernel; `lin(B.wo,att_,ao_,n)`
   follows. After returning from `attn`, reading `att_` is too late.

The prospective **read-only** interception is immediately on entry to
that exact gate call, **while a validated same-layer original attention
scope and successful store are active**. The device reader is queued
before it but may still be running. Enqueue bounded Q, native `att_`,
and resident Q8 reads on the same stream and fence their copies before
releasing the pre-gate packet and invoking the original gate once.
Never attempt to read `att_` at the store hook (reader not yet queued)
or after `attn` returns (output is gated). Do not use an unscoped global
gate hook: `mul_sigmoid` is a shared kernel wrapper with other callers.
The private future dispatcher can use a link wrap or a distinct
validated hook target; this slice installs neither.

The private compiled `native_call` pins actual `Qwen35` block identity,
position, shape, mode and route. `kv_rs_==0` on the admitted HIP layout:
for each K or V, [row][2][256] signed codes and [row][2][8] FP16 scales.
It rejects `STRATA_HIP_PREFILL_FP32` and `STRATA_HIP_SPLIT_ATTEND`
even when set to zero, and needs a valid stream with no capture. The
top-level observer still must require an explicit prompt phase, frozen
expert receipt, single install owner and immutable build/options.

`Scope` matches exact native gate pointers, dimensions and stream,
allows one native store and one original gate, and supplies the sampled
absolute row's Q and pre-gate slice as const pointers. Even if the
original store filled the entire chunk, exposed metadata for each Q8
plane ends at the sampled row inclusive: the future suffix inside
this same eval is not exposed. The callback must not retain device
pointers, change cache or output, or emit an accepted receipt before
the private replay fences and verifies completion. On protocol/copy
failure terminate the attempt; no fallback or partial native rollback
is claimed.

Host strict C++17/UBSan test: correct pre-gate ordering and exact
same-backed horizon, n=1/31/32/128 routing, incorrect output/gate,
dimensions, stream, wrong store and duplicate gate/store, and missing
or failed callback. Actual pinned adapter translation unit compiles
against native Qwen35 and HIP headers. No GPU copy, hook registration,
sparse path, native tensor metric, or model claim follows from this.
