# P1 ablation: four independent K scales

`Herd-SAW-K4-H16-G64-F16/v1` is a distinct CPU diagnostic representation
for one post-RoPE, 256-channel physical K head. Rotate K and Q with the same
orthonormal 16-channel Walsh–Hadamard blocks as the current S4 diagnostic.
Quantize K independently over each of four 64-channel groups: positive
stored binary16 scale from group max-abs divided by 7, nearest-even rounding,
clamp to [-7,7], with -8 reserved. A zero block has scale 1, as in the original
codec. Serialized layout is 128 INT4 code bytes (first channel in the low
nibble), followed by four little-endian scales in channel order. Validate
visible payloads; do not interpret them as the S4/v1 single-scale layout.

The scores for the same native-domain V control are
`sum_i WHT16(q)[i] * code(k,i) * scale(k,i/64) / sqrt(256)`. Apply each
group scale **before** the head-wide sum (or reduce inside each group then
sum the four weighted partials). The divisor is still 16 for the whole
head; it does not become 8. Preserve GQA group mapping, inclusive causal
prefix and the existing softmax. A future GPU implementation must be
a separately attested profile: reduction order can differ under the new
representation even with the same mathematical expression.

| Payload per physical head | Bytes per K row |
|---|---:|
| Existing S4 H16, one scale | 130 |
| G64 candidate, four scales | 136 |

That adds 6 bytes per K row (+4.62%), or 12 bytes per token/attention layer
at the current two physical heads. All values are payload only, excluding
allocation metadata, capacity, staging and unused native backing. With
32-channel native Q8 V (272 bytes per physical head), hybrid payload is
408 bytes per head for K+V vs 402 in the G256 / Q8 V diagnostic.

Standalone CPU regression:
```sh
c++ -std=c++17 -Wall -Wextra -Werror -Ifeatures/saw-int4/include \
  features/saw-int4/src/{codec,attention}.cpp \
  features/saw-int4/tests/fine_key_diagnostic_test.cpp -o /tmp/herd-saw-fine-k
/tmp/herd-saw-fine-k
```

Tested exact nibble and scale bytes including positive/negative ties,
normalized dot and weighted V across groups, causal self/future behavior,
split invariance, invalid width, reserved code and nonfinite half scale.
Strict normal and ASan/UBSan runs passed. Rotated-K squared reconstruction
error on one synthetic heterogeneous-range fixture was 4.16894 (G256)
vs 1.83232 (G64). That isolates only encoding loss on a chosen fixture; it
is not evidence of Sage logits, throughput or a production quality gate.

## Independent gfx1030 diagnostic

`saw/fine_key_gpu.hpp` and the separate `src/fine_key_gpu.hip` implement
the G64 key encoder and the single-launch causal G64 K / native Q8 V
attention span. The encoder accepts contiguous post-RoPE FP32 keys.
It emits 128 code bytes plus four binary16 scale words per physical head
and row into distinct buffers. For an append at row `start`, offset the
two destinations by `128 * start` bytes and `4 * start` words. The reader
takes per-physical-head descriptors and performs the inclusive absolute
prefix calculation on GPU; the Q8 V layout is unchanged.

Standalone `tests/fine_key_gpu_test.hip` compiled and passed on the idle
gfx1030 card. It checked CPU/GPU equality of all packed code and scale
bits across append boundaries, numerical agreement with the FP64 oracle
for 2:6 GQA on split causal spans, masking of invalid future rows,
per-head corruption isolation, and unchanged packed buffers after a
failed write. Malformed descriptor, overflow and alias checks also
passed. This does not establish full-vocabulary Sage quality or speed.

## jykj isolated real Sage gate

Dedicated v4 relink SHA-256
`7add24e80aa4620c20100ad84e916250038d26a1653df535b8e39f169ba3e87e`, with
unchanged native Q8 V. The G64 GPU differential passed on actual gfx1030,
including exact CPU code/scale bits and FP64 grouped causal output.
Each model arm had 33 complete vocabulary rows and each candidate logged
340 paired spans. All three Q8 controls were byte-identical to their prior
equivalents.

| Frozen fixture | Mean KL | Max KL | Top-1 | Technical gate |
|---|---:|---:|---:|---|
| Short Fenwick | 0.00116690 | 0.01094426 | 32/33 | Pass |
| Independent garden | 0.00960511 | 0.03977515 | 30/33 | Fail: top-1 |
| Staged Fenwick | 0.00031296 | 0.00317594 | 33/33 | Pass |

The garden disagreement is at rows 16, 23 and 31. It is an independent task
but has now been used across variants and must not be called a blind holdout
for additional choices. Two unused reference continuations were frozen
before the first G64 result. Next check a same-format control comparison
with the same Q8 K/V writer and the diagnostic attention rather than
choosing another integer group width from the garden alone.

### Native-kernel correctness ablation

On gfx1030 the G64 inverse-H16 decode matched the CPU half bits, including
normal/subnormal values, nearest-even ties, offsets and fail-closed
corruption. The v7 private model relink SHA-256 was
`551ac2cebb951973d4459d6b264b3bf6ac9c6d7644dd473bbe1394a9a57e0178`.
All controls remain byte-identical to the corresponding earlier runs.
Each candidate proved 340 native attention spans and 33 full rows.

| Frozen fixture | Mean KL | Max KL | Top-1 | Technical gate |
|---|---:|---:|---:|---|
| Short Fenwick | 0.00135963 | 0.01115838 | 33/33 | Pass |
| Independent garden | 0.00929597 | 0.04451174 | 31/33 | Fail: top-1 |
| Staged Fenwick | 0.00062894 | 0.01134574 | 33/33 | Pass |

Lower-bit K with original native kernels did not clear every fixture.
This profile deliberately materializes a bounded decoded K stage and
retains an unused native allocation. The result is not capacity, speed,
or rollout evidence. Leave native Q8 live and keep the two not-yet-run
frozen continuations for subsequent verification; don't adjust a profile
from the garden alone.

#### Precision audit and the two remaining garden flips

The exact witness removes every inherited `STRATA_*` flag and does not set
`STRATA_HIP_PREFILL_FP32`, so neither HIP FP32 staged branch is selected in
these runs. Both staged arms use the half-input GEMM path with FP32
accumulation; native Q8 K is first dequantized to half on that path. For
short calls, Sage's 8 queries per KV head and 256 channels select
`attn_score_reg_kernel<8,2,true>` for packed Q8 K and the `false` counterpart
for dense FP16 K; short packed Q8 does not pre-round each dequantized key
component to half. The optional short HIP split route is excluded by the
128-row cap and absent flags. The mixed path uses the same kernel family,
not an assertion of arithmetic identity.

Offline read of the saved full-vocabulary garden score blobs (zero-based
sample row; margins in logit units, not probabilities):

| Row | Native Q8 winner → G64 winner | Q8 gap | G64 reverse gap | Relative shift | Winner ranks in opposite arm |
|---|---|---:|---:|---:|---|
| 16 | 314 → 248046 | 0.028381 | 0.242043 | 0.270424 | both 2 |
| 31 | 3578 → 16665 | 0.088024 | 0.010599 | 0.098623 | both 2 |

These are top-two swaps with small original margins, not evidence of a
roundoff-only cause. The larger swap promotes the end-of-message token.
The existing 31/33 failure stands, and rows sharing one forced prefix are
dependent. The next control separates packed-to-dense Q8 rounding from
G64 reconstruction: evaluate packed Q8, dense FP16 decoded from the same
Q8 K, and dense FP16 decoded from G64 K, on one fixed Q/V/prefix and with
the ordinary packed native output driving the replay. No fresh fixtures
are consumed by this diagnostic.

#### Fixed-input v8 control

Run the standalone driver through `p1_logits_witness.py --dense-k-tensor`
with the arguments and idle-card admission in [P1-OWNER.md](P1-OWNER.md).
The two diagnostic dense reads use one Q, identical native Q8 V bytes,
the same bounded causal prefix and the same native FP16-K reader; only
the materialized K changes. The native packed Q8 output runs last and is
the only one fed to the model. The witness rejects incomplete spans and
requires the candidate's complete logits to match the native replay
bitwise. It does not turn this diagnostic into an acceptance test for
using G64 as the actual owner.

The private v8 relink SHA-256 was
`d2b6855adbae98b498482d362b6c4ad40c0c3ceece11c9c16b69d88d9c28e92d`.
The standalone gfx1030 dense-Q8 converter test passed its pinned-expression
and FP64-rounded oracles and fault checks. On staged Fenwick, all 33
full-vocabulary rows were byte-identical to the native control and its
previous v7 repeat. In the ten real staged 57-row spans, packed Q8 and
dense Q8 gave **2,334,720/2,334,720 bit-identical pre-gate channels**;
changing only dense Q8 K to dense G64 K gave a maximum absolute activation
difference of 2.299398 and pooled RMS 0.033182. On the 330 short spans of
the same replay, the respective packed/dense-Q8 and dense-Q8/G64 maximums
were 0.010911 and 1.879583; pooled RMS 0.00011329 and 0.027426. These are
absolute activation units, not normalized errors, probabilities, or
full-model logit deltas. Pooled RMS weights each span by its channel count.

Garden v8 also replayed all 33 logits rows byte-for-byte against its
native control and the previous v7 native repeat. Across 340 short
spans (2,498,560 channels), packed vs dense Q8 K had max 0.008703 and
pooled RMS 0.00013182; dense Q8 vs dense G64 K had max 2.378248 and
pooled RMS 0.030990. At the token positions which produced the prior two
garden flips (absolute positions 44 and 59), the maxima across the ten
layers were 0.003441 vs 1.407164 and 0.006868 vs 0.980419, respectively.
This establishes a substantially larger K-representation effect than the
packed/dense reader effect for these fixed inputs. It does not trace a
unique cause through the later model layers to either individual token
decision. The standalone parity test also passed through the registered
CMake/CTest target on gfx1030. The two unseen frozen fixtures were not
used. No G64 promotion or live configuration change follows.
