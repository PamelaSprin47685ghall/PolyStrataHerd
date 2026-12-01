# Staged pre-gate arithmetic, not a change of support

Pinned upstream `d62dfacbe185dfbb447e79c5fb1091ae189afc64`, resident
Qwen35 Q8 observer only. This is source-derived arithmetic, not a new
measurement, production change, comparison threshold, or residual attribution.

## The exposed q30 dispatch

* `qwen35.cpp:attn`: first prompt call has `pos=0,n=57`, hence staged
  (`n>=32`); preflight rejects recording, alternate attention flags,
  ring/split paths and `STRATA_HIP_PREFILL_FP32`. Native resident
  `attend_batch` therefore keeps level 0 / half products; D256 plus non-null
  Q8 operands excludes the FP16-cache-only flash branches. No bias,
  window, ring, whole, or sink argument is active.
* `engine.cpp` sets `rows_=128` (no dump; `prompt_batch=128`,
  `max_context=8192`). `qwen35.cpp:alloc_caches` gives
  `chunk_=clamp(16*2^20/(16*8192), fewest, 128)=128`, irrespective of the
  valid lower bound. Score scratch has 16,777,216 floats, hence
  `cells=(16,777,216/3)*2=11,184,810` using integer division.
  `work_halves_=2048*2*256` per operand, capped at 2,048 key rows.
* `kernels.cu:attend_batch` has one query chunk, `c=57` (output cap is
  512 queries and the other caps exceed 57). Its grouped columns are
  456 per KV head, with head groups 0–7 and 8–15. `n_keys=57`,
  `fit=11,184,810/(57*16)=12,264`, and the aligned block cap is
  12,256. With workspace/remaining caps the actual key partition is a
  single physical block **[0,57)**. q30 is logical query slot 30; for
  head `h` its softmax block index is
  `(h/8)*456 + 30*8 + (h%8)`. Causal mask takes [0,31) and writes
  exact zero weights for [31,57). The physical GEMMs still span the
  larger block; the host observer captures only [0,31). Nothing here
  assumes poisoned non-finite physical masked operands are safe in a GEMM.
  There is no inter-key-block rescale for this call. q57 instead takes the
  short resident path and is outside this derivation.

## Running top and the rounding witness

`attn_group_kernel` casts Q to half; `dequant_q8_kernel` multiplies the
resident signed code by the decoded half scale in FP32 then writes the
product in half. The scores GEMM uses half inputs and FP32 output. In
`attn_softmax_block_kernel`, let `t'=max(t, block_visible_max)`. Each
visible key in this block contributes a half-rounded
`w=round16(expf(score-t'))`; the FP32 denominator sums **these rounded
weights**, and the value GEMM consumes the same half weights. For a
subsequent block, the earlier denominator and numerator are multiplied
by the FP32 factor `expf(t-t')` before adding the new block. That earlier
contribution is not converted back to half. Empty-visible blocks are
identity (with actual finite physical operands). The final numerator is
scaled by the reciprocal denominator.

With both scores `[-18,0]` and values `[32768,0]` in one key block,
`exp(-18)=1.52299797e-8 < 2^-25`, so FP16 round-to-nearest sends the first
weight to zero. Split those same two keys into consecutive singleton
blocks: the first initially has weight 1, then the late maximum scales
its FP32 numerator by `expf(-18)`. The result is about
`0.000499056`, with **identical causal support and values**. This
illustrates partition dependence in general, and half-weight rounding
in the actual one-block q30 case, but not a cross-block explanation of
q30's residual. Staged Q/K/V casting and product/reduction ordering are
other declared arithmetic differences from the float64 same-backing
ideal. Wrong key IDs, masks, GQA, layout, source bytes or decode are
correctness failures, not examples of those arithmetic differences.

Run `python3 features/bfla-v2/tests/stage3_staged_arithmetic_test.py`.
The scalar fixture isolates these rounding points, validates the source
geometry, and contrasts physical and visible spans. It is not a BLAS or
device-exp emulator. No measured residual can be apportioned without
the actual captured operands and a matching arithmetic comparison.
