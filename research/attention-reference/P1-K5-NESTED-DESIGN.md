# Predeclared K5/H16/G64 narrow precision experiment

**Proposed, not implemented or GPU-tested.** Keep the H16 transform, the
64-channel boundaries, the stored G64 base scales, the Q8 V implementation,
and the existing native dense-FP16-K attention reader fixed. Change only K
code precision. This choice follows a grid-nesting argument independent of
individual prompts, not optimization against the exposed Garden sample.

## Representation

Provisional identifier: `Herd-SAW-K5-H16-G64-NestedF16/v1`. For a physical K
head of 256 post-RoPE channels, run the existing FP32 H16 transform. For
each group, keep the **exact same** binary16 base scale `s` as G64: choose
from peak/7 with existing tie-to-even, subnormal and reject policy. Decode
`s` to FP32, then multiply by 0.5 **in FP32**. Do not store `s/2` in
binary16: the minimum stored binary16 scale must still halve exactly.
Quantize against the finer step `s/2` with nearest-even and clamp to
`[-14,14]`. Retain zero-group base scale 1 and zero codes. Reuse G64's
checked division/midpoint technique with 14 (not two-step rounding of an
existing INT4 code); a half scale multiplied by the midpoints here is
exactly representable in FP32.

Store 160 code bytes then four little-endian 16-bit scale words in the
serialized row. Within each group of 8 channels, pack each two's-complement
code's low 5 bits, channel 0 at bit 0 of a 40-bit little-endian word.
Reject codes -16, -15, and +15, any invalid stored scale, malformed
descriptor, arithmetic/extent overflow, and nonfinite reconstructed
components. On GPU retain split code/scales buffers and checked append
offsets 160 bytes / four words per physical head per row. Keep
`H16` block scale-sharing; decode to FP32, inverse rotate, then do the
same one native FP16 materialization as G64. The inverse intermediate
coefficient is at most `16*14=224`; a product with a positive binary16
base scale uses at most 19 significant bits and a final power-of-two
rescale, so FP32 does not add a rounding at this stage.

Use a distinct format/owner profile so existing G64 artifacts or archive
headers cannot be interpreted as K5. This first experiment is the private
short-context native reader only; it must not silently substitute packed Q8
or G64, open long contexts, claim released storage, or change service
defaults. Use provisional cache visibility and the same commit/poison
behavior for any K5 decode/read failure.

## Why this experiment

For the actual FP32 transformed input `z` and fixed `s>0`, G64 represents
`{c*s : c=-7,...,7}`. K5 represents `{k*s/2 : k=-14,...,14}`. The first
set is a subset of the second (map `c` to `2c`), so the exact nearest
transformed-space squared error cannot increase for any channel; summing
establishes the same for a row. If peak is `m`, a conservative per-channel
bound becomes `max(s/4, max(m-7s,0))`, compared with G64's
`max(s/2, max(m-7s,0))`. The saturation endpoint is identical. This
does not improve an error dominated by endpoint clipping; even minimum
nonzero scales require this term. FP32 forward-transform error is
unchanged when comparing the same inputs.

Orthogonality preserves the L2 bound after exact inverse H16. The extra
native FP16 rounding term must still be accounted for, and exact
rotated-space improvement does not guarantee monotone attention or
full-model error. For fixed Q, the ideal score error remains at most
`||q||_2 ||delta_K||_2 / 16`; compare against the effective native Q8
control independently. The total Sage forward trajectory, expert selection
and top-1 cannot be certified by this one-layer bound. Keep the existing
all-33 quality gates: mean forward KL <= 0.01, max <= 0.1 and top-1 >=
95% (at least 32/33), unchanged from prior experiments.

| Bytes per physical head/token | K | Q8 V | K+V |
|---|---:|---:|---:|
| Native Q8 | 272 | 272 | 544 |
| G64 K4 | 136 | 272 | 408 |
| Proposed nested K5 | 168 | 272 | 440 |

This is +32 K bytes/head over G64, -104 vs native Q8. With two physical
heads and ten full-attention layers the payload delta is +640 bytes/token
over G64, -2,080 vs Q8. Per 8,192/524,288 positions that saves
16.25/1,040 MiB vs native or costs 5/320 MiB vs G64, respectively.
These are row-format arithmetic, not capacity: the private owner retains
native storage and materializes dense K for the native reader. Neither
the extra staging nor codec launch costs are included.

## Frozen order of engineering checks

1. CPU specification/reference: compare physical byte layout, sign and
   nibble/word crossings, exact integer grid properties and equal scales,
   zero groups, extrema, half midpoint ties, minimum subnormal scale,
   clipping, reciprocal-rounding edges, reserved code and nonfinite
   rejects. Validate at least two independent deterministic varied-scale
   synthetic sets, not fitted to a prompt. Enumerate all 32 code patterns.
2. Standalone HIP differential when approved and idle: compare CPU bytes,
   FP16 reconstruction bits and malformed statuses on mixed lengths and
   two physical heads; verify checked offset/appends, out-of-bounds,
   GQA ordering, causal self/future masks, device/stream contract, and
   fault-induced no publication under the exact P1 path. Cover n=1,
   n=31 and n=32, the short/staged reader boundary. GPU test is not a
   throughput or quality claim.
3. Freeze one K5 profile, build digest and run plan. On identical fixed
   Q/V/prefix inputs compare packed native Q8 and dense Q8 (reader
   control), then dense K4 and dense K5 with the same FP16-K reader.
   Preserve native Q8 driving the diagnostic replay. Use the existing
   exposed Short Fenwick, Staged Fenwick, and Garden inputs; report all
   results and never choose an alternative code length after seeing them
   in this experiment. Record K reconstruction error and full pre-gate
   residual metrics by route, rather than only examples at old flip rows.
4. Only after diagnostics, actual G64/K5 owner paths get paired evidence
   versus matched native Q8 for those same exposed engineering fixtures,
   in the preregistered order with full 33-row KL/top-1 receipts,
   post-load flags, exact binary and matched expert placement. Include
   failure as failure. Passing these familiar fixtures is insufficient
   for quality acceptance; the independent frozen panel remains separate,
   and no reserved/sealed fixture is part of this engineering matrix.

A small deterministic CPU-only lattice proof check is available as
`python3 research/attention-reference/p1_k5_nested_design_test.py`.
It does not exercise a real K5 codec or any live model.
