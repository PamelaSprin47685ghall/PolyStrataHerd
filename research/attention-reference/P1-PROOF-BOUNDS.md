# P1 G64 / native reader: causal and numerical bounds

**Scope:** PolyStrata upstream `d62dfacbe185dfbb447e79c5fb1091ae189afc64`,
private Sage `Herd-SAW-K4-H16-G64-F16/v1` K and native Q8_0 V, bounded
batch-zero resident text, no graphs, draft, alternate window/ring or split
routes. This is a source audit and a conditional mathematical bound, **not** a
new Sage measurement, production validation, or an end-to-end accuracy claim.
Refer to [the G64 ablation](P1-K-FINE.md) for the measured regressions and
[the evaluation panel](P1-EVALUATION-PANEL.md) for acceptance. Here
`r` denotes an absolute cache row; a KL is in nats.

## 1. What the code actually does

| Stage | Source and domain |
| --- | --- |
| Project/normalize | `features/kv-runtime/p1-trace/trace.cpp`, `owner_attend`: preserve pinned Q/K projections, head normalization, RoPE and original positions; V uses the pinned projection and Q8 writer. |
| G64 encoding | `features/saw-int4/src/fine_key_gpu.hip`, `encode_fine_key_kernel`: normalized H16 of post-RoPE FP32 K, then four separate G64 scales, each for four aligned H16 blocks. |
| G64 inverse | Same TU, `decode_fine_key_native_f16_kernel`: expand signed nibbles and exact positive FP16 scales, inverse H16, round to FP16 in the native post-RoPE domain. No second Q8 quantization of K. |
| Native read | `features/kv-runtime/p1-trace/native_q8_reader.hpp`: mixed dense FP16 K / native Q8 V; `rows < 32` calls `attend`, otherwise `attend_batch`. Query stays in native coordinates. Same layer's `mul_sigmoid` and output projection follow. |
| Control | Native Q8 K and V. Short reader multiplies FP16 K scale by signed integers in FP32; staged reader dequantizes packed Q8 K to FP16. In the admitted staged policy both use half-input GEMMs with FP32 accumulation; the native softmax staging stores exponential weights as half. |

The GPU encoder first checks finite source and forward transform. For group
`g`, let `z_i` be the **actual forward butterfly FP32 outputs** and
`m_g = max |z_i|`. For `m_g = 0`, store scale 1 and zero codes. Otherwise
store `s_g = RN16_even(m_g / 7)`, except the minimum stored scale is the
positive binary16 subnormal `2^-24` and overflow is rejected. The GPU
`peak_to_scale` rejects `m_g >= 7*65520`, then corrects FP32 division
double-rounding using adjacent half midpoints multiplied by 7. Scale and
code corrections use comparisons against the original input. For a
representable positive stored scale, the resulting code is
`c_i = clamp(RN_even(z_i/s_g), -7, 7)`; the implementation takes a magnitude
and restores its sign. The code update compares with `(n±1/2)*s_g` to avoid
false FP32 division ties. These midpoint products are exactly representable
in FP32; for normal IEEE FP32 division the initial code/scale guesses are
within one adjacent rounding bin when a correction is needed. Packed
nibbles are low-channel first; `-8` is reserved. The CPU codec computes
forward H16 in binary64; the code does not say GPU H16 and binary64 H16
are equal for every projected vector. A valid row has finite positive
scales; inverse rejects negative/zero/Inf/NaN scale bits, reserved code,
and a decoded native component that would round to a half infinity.

## 2. Conditional causal invariant

Let a layer have `p` logical live rows before appending `n` consecutive
positions. Admission checks single owner, correct full-attention layer,
matching logical position and `0 <= p < p+n <= 128`. The append uses absolute
range `[p,p+n)` on separate K/V arrays bound to one stream/device. Encode,
math and status copy are ordered on that stream, and the store checks
completion and all applicable statuses before exposing length `p+n`.
For mixed native read, materialization checks both heads' decoded statuses
before borrowing native scratch. The read adapter additionally requires
`committed_rows == p+n`, rejects graph capture, sets window and ring to zero,
uses `whole=false`, and fences before the next use of the staging workspace.

For query offset `t` in a call, `0 <= t < n`, its exact logical support is
`{0,...,p+t}`, with self included; physical K/V head is
`floor(query_head / 8)`. Source proof: pinned `kernels.cu` has
`attn_rows(P, 0, -1) = P+1` with lower bound zero. Short
`attn_softmax_body` normalizes the per-query interval and zeroes other
weights; staged `attn_softmax_block_kernel` intersects that interval with
the current key tile and only valid rows contribute to its normalization.
Its values GEMM reads zero weights for invalid rows. The array grouping is
eight query heads per physical head (`16/2`) and the score scale is
`1/sqrt(256)=1/16`, not `1/sqrt(64)`. Induction over accepted calls from an
empty layer proves that every included row belongs to the unique accepted
prefix, no row repeats or gaps occur, and no later position receives
positive attention weight. A prefilled chunk can change arithmetic order
or even dispatch; logical prefix equality is not bitwise split invariance.

This is a statement about **successful finite arithmetic and valid backing**
in these routes. Some span-wide kernels physically read other rows;
masking is not memory isolation, and nonfinite values/errors can reject the
whole call rather than preserve its earlier rows' outputs. Host pointer
checks alone cannot establish device allocation bounds. The
initial implementation advanced the layer's row count after the diagnostic
attention but before its optional native replacement, so a rejected
inverse could leave rows marked committed. The guarded implementation
passes a provisional view to the selected reader, leaves the committed
frontier untouched on rejection, and invalidates the affected store(s) on
unwind. Publication is per layer, after the selected attention reader has
fenced and the gate/projection launch check passes. It is not an
all-layer transaction: a later model-layer error still aborts the
private episode rather than rolling the engine back. No claim
extends to graph capture, speculative rollback, archive restore, multiple
sequences, or a second resident episode without independently verified reset.

## 3. Quantization and score bounds for a fixed prefix

Write `H` for block-diagonal normalized Sylvester H16 and `k` for the finite
input post-RoPE FP32 K represented as a real vector. In exact arithmetic
`H=Hᵀ=H⁻¹`; it preserves the Euclidean norm. The stored rotated vector
is `w_i=s_g c_i`. For `m_g>0`:

```text
|w_i-z_i| <= B_g = max(s_g/2, max(m_g-7*s_g, 0)).
||w-z||_2 <= (sum_g 64*B_g^2)^1/2.
```

Inside the available representable interval the nearest code is within
half a step; outside, saturation returns the nearest endpoint. For a zero
group set `B_g=0`. Alternatively compute the actual residual `||w-z||_2`.
Do not assume `s_g/2` for all accepted rows: if
`s_g=2^-24` and `m_g=10*s_g`, then the ideal scale rounds down to `s_g`
and the peak channel error is `3*s_g`. This is an admitted scale case,
not an overflow.

In the inverse GPU butterfly all sixteen channels share one scale. The
intermediate coefficients of `s_g` are integers of magnitude ≤112
(`16*7`); the scale has ≤11 significant bits and the coefficient ≤7,
so each product/sum needs ≤18 significant bits, within normal FP32.
The final factor 1/4 is exact and no nonzero intermediate of this
integer-times-half construction is near FP32 underflow. Thus under IEEE
arithmetic the inverse's first narrowing is the final `RN16_even`; this
does **not** make the forward transform exact. Let
`e_H=||z-Hk||_2` and `e_16=||RN16(Hw)-Hw||_2`. The exact reconstruction
`k_G=RN16(Hw)` obeys

```text
||k_G-k||_2 <= e_H + ||w-z||_2 + e_16.
```

Here `e_H` can be enclosed from the actual hardware outputs and an exact
or outward-rounded transform on the fixed input. Under round-to-nearest
FP32 with normal intermediates and no overflow, each forward residual
also satisfies the standard four-butterfly bound
`|(z-Hk)_i| <= gamma_4/4 * sum_{j in its H16 block}|k_j|`,
where `gamma_4=4u/(1-4u)` and `u=2^-24`. This bound must be amended for
underflow/FTZ or replaced with a verified actual residual. Compute
`e_16` from the stored half bits, or use local half-ULP absolute error,
including subnormal rounding. No distributional or relative-error
assumption about projected K is required for the actual-residual bounds.

Compare to the **effective decoded native control K** `k_N`, not to
unquantized K while calling it Q8 error. Use the exact emitted native bytes,
short FP32 product or staged half conversion as appropriate. At fixed Q
(unsigned integer head index suppressed), valid row `r` has ideal scores
`a_r=q·k_N,r/16`, `b_r=q·k_G,r/16`. Use the route's effective query
(FP32 short, staged FP16) and same effective Q8 V. Thus

```text
delta_r = b_r - a_r
|delta_r| <= ||q||_2 ||k_G,r-k_N,r||_2 / 16.
R = max_r delta_r - min_r delta_r
  <= 2 * max_r |delta_r|.
```

A tighter interval may use exact/outward-rounded dot differences rather
than norms. Without the control K bytes one can only add an independently
bounded `||k_N-k||_2` to the G64 reconstruction bound. To bound a sampled
float score delta, add both routes' certified score computation errors to the
respective row intervals. Short and staged dispatch do not share all
intermediate rounding; a generic BLAS label is not a certified bound.

## 4. Exact softmax and value mixing

For a common finite support, let `P=softmax(a)`, `P'=softmax(b)` and
`R=osc(b-a)` as above. Adding any common constant to the score error is
irrelevant. Then:

```text
KL(P||P') = log E_P[exp(delta)] - E_P[delta] <= min(R, R^2/8).
TV(P,P') = (1/2) sum |P'-P| <= tanh(R/4).
||sum_r (P'_r-P_r) v_r|| <= diam({v_r}) * tanh(R/4).
```

The KL identity is the ratio of the two partition functions; the quadratic
bound is Hoeffding's lemma for a scalar variable in an interval of width
`R`, and the linear bound uses its endpoint range. For TV, write
`L=P'/P`, so `E_P L=1` and `L in [l,u]`, with `u/l=exp(R)`. The chord
bound for `(L-1)_+` gives TV ≤ `(1-l)(u-1)/(u-l)`. At fixed ratio this is
maximized at `l=exp(-R/2)` and `u=exp(R/2)`, giving `tanh(R/4)`;
`R=0` has TV zero directly. For the output, split the coefficient
difference into equal positive and negative mass TV; their normalized
vectors are both in the V convex hull, whose diameter is the original
point-set diameter in the chosen norm. For a single V channel the diameter
can be its max minus min, not twice its max magnitude. If V changes,
add `max_r ||v'_r-v_r||`; if Q changes also add
`||q'-q||_2 ||k_N,r||_2/16` to that row's score bound, using
`||q'||_2` on its K-difference term.

These formulas compare exact mathematical attention on specified tensors.
Native short exponentiation/reduction and staged half weights/online
merges, products, and output normalization have additional arithmetic
residuals. One valid pre-gate certificate adds the two independently bounded
attention-output residuals in the same norm to the mathematical term.
Fixed-input, same-byte comparisons can **measure** those residual effects
for the tested inputs but cannot bound every admitted prompt unless the
underlying arithmetic or all relevant inputs are covered. With a *fixed*
gate and projection, the ideal sigmoid multiplication has operator norm
≤1, then the output perturbation is amplified by at most the projection
operator norm; if the gate input itself changes it needs an additional
term (sigmoid derivative ≤1/4 plus the corresponding activation bound).
Neither fixed-input assumption survives arbitrary layer propagation.

## 5. What would certify full-vocabulary KL or top-1

Apply the same softmax theorem to finite *model* logits `x,y` over the
full vocabulary. For each evaluated sample let
`D=osc(y-x)=max_i(y_i-x_i)-min_i(y_i-x_i)`. A sufficient certificate for
the existing KL gates over a panel is
`mean(D^2) <= 0.08` and `max(D) <= sqrt(0.8) ≈ 0.894427`;
`D <= sqrt(0.08) ≈ 0.282843` everywhere suffices for both. If only
`||y-x||_inf <= E` is known, then `D <= 2E`, less tight. These
conditions are sufficient, not necessary; use outward-rounded bounds if
calling them certificates.

For a native top token `i*` with positive margin
`m=x_i* - max_{j≠i*} x_j`, the candidate retains it if `m > D`. More
precisely require `(y_j-x_j)-(y_i*-x_i*) < x_i*-x_j` for every rival.
Equality needs an explicit tie rule. The ≥0.95 top-1 gate follows
from such a certificate on at least `ceil(0.95*N)` of the prescribed
`N` rows, not from a margin on selected successful rows. Small KL
alone never implies top-1: with `x=(a,-a)`, `y=(-a,a)` and any `a>0`,
top-1 swaps while KL is `2a*tanh(a) -> 0`. Equally low logits on
other tokens preserve the example for a larger vocabulary.

The local K/attention theorem supplies neither a bound on model-level
`D` nor a uniform positive lower bound on native margins. Across layers
and positions Q, native V and candidate K inputs diverge even under
teacher forcing; only the token IDs are held fixed. A layer-composed
certificate would need activation and arithmetic enclosures, recurrence
and residual bounds, and router-selection stability (or explicit bounds
across switched experts); hard top-k expert routing need not have a global
Lipschitz constant across a route tie. Free generation can amplify a single
top-1 flip. There is no proven whole-model bound here. The measured G64
native-reader case that failed top-1 in the ablation remains a failure,
not something small mean KL or the causal proof can override. Keep the
frozen full-vocabulary and separate generation tests as acceptance gates.

## 6. Scorer consistency: a sharp KL floor for a top-1 flip

Let the fixed native winner have probability `a` and the largest other
native probability be `b`. For any candidate that chooses a different
winner, its forward KL is at least

```text
floor(a,b) = a log(2a/(a+b)) + b log(2b/(a+b)).
```

For a particular challenger with native mass `b_j`, a flip implies the
candidate's challenger mass is at least its old-winner mass. Decompose KL
into the distribution on the pair vs. its complement and the two
conditional distributions. For fixed candidate pair mass, the binary
conditional cross-entropy is minimized by equal candidate masses: its
unconstrained minimum has the opposite ordering, and it is convex.
The outer and complement terms are minimized by preserving the native
pair total and all outside probabilities. The minimizing pair therefore
has both masses `(a+b_j)/2`. The result decreases with `b_j <= a`
(derivative `log(2b_j/(a+b_j)) <= 0`), so the runner-up gives the smallest
floor. It is attained if the boundary tie is assigned to the challenger,
otherwise approached by strict flips. An original native tie gives zero;
that is consistent with arbitrarily cheap flips. A scorer may use this
as a consistency diagnostic with numerical slack, not as a quality gate
or a substitute for receipt binding: a consistently mispaired probability
comparison can still satisfy the inequality.

## Synthetic checks

```sh
PYTHONDONTWRITEBYTECODE=1 python3 research/attention-reference/p1_proof_bounds_test.py
```

The standalone CPU checks cover the subnormal clipping example, the
inverse-butterfly exactness examples across all positive finite half scales,
attention and KL bounds at varied prefix lengths, and a sharp TV / small-KL
top-1 counterexample. They support the derivation without running Sage;
they do not certify actual HIP arithmetic.
