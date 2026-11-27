# DFlash2 forward semantics — checked against z-lab/dflash

Source checked: `https://raw.githubusercontent.com/z-lab/dflash/main/dflash/model.py`
(642 lines, read in full). `config.json` is not in that repository (HTTP 404 at
`/config.json` and `/dflash/config.json`); the checkpoint's own `dflash_config`
is the authority and must be read from the GGUF, not from a default.

This file records a comparison, not a proposal. Each row names the upstream line
that decides the behaviour and the local file that must match it.

## 1. Order of operations per layer — matches

Upstream `Qwen3DFlashDecoderLayer.forward`:

```
residual = h
h = input_layernorm(h)
h, kernel = attention_conv.prepare(h)          # conv, then q/k/v
h = self_attn(h, target_hidden)                # q/k/v + q_norm + k_norm + rope + sdpa + o_proj
h = attention_conv.finish(h, kernel)           # conv on o_proj output
h = residual + h
residual = h
h = post_attention_layernorm(h)
h, kernel = mlp_conv.prepare(h)
h = mlp(h)                                     # gate/up/down + silu
h = mlp_conv.finish(h, kernel)
h = residual + h
```

`forward/model/src/model.cpp` and `forward/model/src/forward_gpu.cpp` do the same:
`conv(AttnConv) → Query/Key/Value → attention → Output → finish_conv → +hidden`,
then `conv(FfnConv) → Gate/Up → swiglu → Down → finish_conv → +hidden`.
`forward/conv/src/dynamic_conv.cpp` matches `_grouped_dynamic_convolve` exactly,
including the truncated online rows (`available = min(row+1, kernel)`), the
`(base[offset] + dyn[row,offset,group]) * x[row-offset]` sum, and the
`kernel*groups` halves that `prepare` and `finish` consume.

## 2. Context path — matches

Upstream `DFlashDraftModel.forward`: `target_hidden = hidden_norm(fc(target_hidden))`,
projected once before the layer loop, with `fc = Linear(len(target_layer_ids)*hidden, hidden, bias=False)`.
Local: `proj(Context) → rms_norm(context_norm)` once, outside the loop. Same order,
same bias-free shape (`taps*hidden → hidden`).

`extract_context_feature` concatenates `hidden_states[layer_id + 1]` over
`target_layer_ids` along the last axis, so the row layout is `[tap, hidden]` with
the tap outermost. Local uses `input_width = hidden*taps` with the tap contiguous
in the same order, which matches. The layer index set itself belongs to the
capture contract (`Loader::target_layers()`), not to this file.

The checkpoint's Hugging Face `dflash_config.target_layer_ids` is
`{1,6,11,16,22,27,32,37}`. Its GGUF stores each value plus one, as
`dflash.target_layers = {2,7,12,17,23,28,33,38}`. Those GGUF values are
hidden-state ordinals: `hidden_states[0]` is the embedding, and ordinal `n`
is the output of zero-based target layer `n-1`. The capture adapter accordingly
matches `il + 1` against the GGUF list. The draft has six transformer blocks;
the eight captured target layers are a separate count. The checkpoint's
explicit list, rather than a list inferred from the draft block count, is the
capture contract checked by `Loader::target_layers()`. The source configuration
is available at `https://huggingface.co/aminya/Qwen3.6-35B-A3B-DFlash2-GGUF/raw/7e35f195b97eb840fe20fed6e6770f3b3ad065df/config.json`.

## 3. Attention — a different mask formula, closed by a load-time check

Upstream decides both flags from the checkpoint:

```python
layer_type = layer_types[layer_idx] if layer_types else "full_attention"
is_causal = getattr(config, "is_causal", None)
self.is_causal = layer_type == "sliding_attention" if is_causal is None else bool(is_causal)
self.sliding_window = config.sliding_window if layer_type == "sliding_attention" else None
```

and builds its mask from **sequence lengths, not position_ids**:

```python
query_position = key.shape[-2] - query.shape[-2] + arange(q_len)
key_position   = arange(k_len)
if is_causal: visible &= key_position <= query_position
if sliding_window is not None:
    visible &= query_position - key_position < sliding_window
    if not is_causal: visible &= key_position - query_position < sliding_window
```

Local masks with **absolute positions**, and applies the window to both directions on
every layer (`forward/attention/src/attention.cpp`). Upstream applies `sliding_window`
**only** when `layer_types[layer_idx] == "sliding_attention"`; with the default
`full_attention` the window is `None` and, at `is_causal=false`, no mask at all. The two
definitions therefore agree exactly when every layer is sliding attention *and* the
prefix positions are contiguous and immediately precede the block. `proposal_gpu.cpp`
enforces the contiguity half; the loader enforces the layer half.

The checkpoint answers the layer question instead of a default: its
`dflash.attention.sliding_window_pattern` is six `true`s, which is the converter's
rendering of the draft `config.json` `layer_types` of six `sliding_attention` entries.
So the local unconditional window is the checkpoint's own semantic, not an
approximation, and the 2048-token receptive field is the model's design: upstream and
local both drop keys further back, so a prefix longer than the window behaves the same
in both. The earlier worry here — that a long prefix would be mis-masked and quietly
weaken the draft — cannot arise for a six-`true` checkpoint. It would arise only for a
checkpoint with a full-attention layer, and such a checkpoint is now refused
(`features/dflash2/loader/src/loader.cpp` requires six `true`s) instead of being run
under the wrong mask.

Settled, not an assumption: `loader/src/loader.cpp` reads these fields from the
checkpoint metadata and refuses the model when any value differs from what the local
kernels implement — `dflash.block_count`, `context_length`, `embedding_length`,
`feed_forward_length`, `attention.head_count`, `head_count_kv`, `key_length`,
`value_length`, `block_size`, `conv_kernel_size`, `conv_group_size`,
`selector_rank`, `selector_top_k` (all `require_integer`), plus `rope.freq_base`,
`attention.layer_norm_rms_epsilon`, `attention.causal` (must be `false`),
`attention.sliding_window` (must be `2048`), `attention.sliding_window_pattern` (must be
six `true`s) and `target_layers` (must equal `{2,7,12,17,23,28,33,38}`). A missing key
is a hard refusal, so an unread `is_causal`/`sliding_window` can no longer reach the
kernels as a silent default.

The rotated width is checked the same way, because the rotary kernel turns all
`attention.key_length` dimensions: `dflash.rope.dimension_count`, when present, must be
`128`, and `dflash.rope.dimension_sections`, when present, must be four integers that
sum to `64` (half the rotated width) with every entry after the first zero. That accepts
the checkpoint's `[64,0,0,0]` and refuses both a partial rotation (a smaller sum) and a
multimodal split (a non-zero later section), which the local single-axis rope cannot
express.

Everything else in attention matches: `k_norm` applies to the concatenated
prefix+noise, `q_norm` applies to the block rows only, rope for `q` uses the last
`q_len` positions (`cos[..., -q_len:, :]`), scaling is `head_dim**-0.5`, and
`v` is not normalized.

## 4. Logits — a hard-coded default, now closed at load time

Upstream `DFlashDraftModel.compute_logits`:

```python
logits = output_head(hidden) * float(_draft_value(config, "output_multiplier", 1.0))
softcap = _draft_value(config, "final_logit_softcapping")
if softcap is not None and float(softcap) > 0:
    logits = tanh(logits / softcap) * softcap
```

`forward/model/src/draft_output.cpp` returns `engine_.output_` logits unchanged and
its comment asserts the multiplier is one and there is no softcap. That assertion
was never checked against the checkpoint. A non-1.0 multiplier preserves argmax,
so a wrong value hides at `temperature=0`, but it changes every selector score
(`unary`, hence every `temperature>0` distribution). A positive softcap preserves
argmax too, because `tanh(x/c)*c` is strictly increasing in `x` for `c > 0`; it
compresses every score, so it moves the selector order at `temperature>0` and every
probability threshold, but not the greedy token. Argmax preservation is exactly why
both values stayed invisible to a greedy comparison — it is not evidence that either
value is the default.

Now enforced, not assumed: `loader/src/loader.cpp` refuses a checkpoint whose
`dflash.logit_scale` or `dflash.embedding_scale` (the GGUF converter's names for
`output_multiplier` and `input_embedding_scale`) is present and is not `1.0`.
It also rejects conflicting legacy `dflash.output_multiplier` and
`dflash.input_embedding_scale` fields, and a positive or non-finite
`dflash.final_logit_softcapping`. An
absent key keeps the upstream default (`1.0`, `1.0`, none), which is exactly what
`draft_output.cpp` and `TargetTokenIO::embeddings` implement. A checkpoint that wants a
different multiplier or a live softcap is a load failure instead of a silent rescale.

## 5. Draft embeddings — same shape of assumption

Upstream: `_raw_input_embeddings(target, ids, float(_draft_value(config, "input_embedding_scale", 1.0)))`.
Local `TargetTokenIO::embeddings` reads the unscaled table, which is correct for
scale `1.0`. The loader now refuses any other value (see section 4), so the unscaled
read can no longer disagree with the checkpoint.

## 6. Selector — matches, with one reproducibility caveat

Upstream `CandidateSelector.select`:

```python
unary, candidates = torch.topk(logits, self.top_k, dim=-1, sorted=False)
hidden = self.hidden_projection(hidden)                       # bias=False
scores = unary[:, p] + einsum("br,bkr->bk",
            predecessor_codebook(predecessor) * hidden[:, p],
            successor_codebook(candidates[:, p]))
predecessor = candidates[:, p].gather(-1, index)
```

Local `selector/src/selector.cpp` computes
`score = logits[k] + Σ_r predecessor[anchor][r] * projected[r] * successor[k][r]`
with `projected = hidden_projection · h`, exactly the same scalar. `bias=False` is
honoured (no bias tensor is read). Selection advances `anchor` to the chosen token.

Caveat: upstream uses `topk(sorted=False)`, whose order is unspecified, and
`sorted=False` order feeds `multinomial` at `temperature>0`. Local sorts candidates
deterministically by `(logit desc, id asc)`. Argmax is unaffected; a sampled path
is not, so a token-exact comparison with upstream at `temperature>0` will diverge
without an upstream-side pin of the candidate order. This is a reproducibility
limit of the comparison, not a model bug.

## 7. Block shape — matches

Upstream `draft_hidden = model(...)[:, 1 - verify_size:, :]`, i.e. the last
`verify_size - 1` rows: the anchor row is excluded and row `i` predicts the token
at `first + i + 1`. Local `proposal.cpp` uses `state.data() + hidden` (skip row 0)
and asks the selector for `rows - 1` positions. Same.

`block_size` defaults to 16 upstream; local caps at 8 rows. That is a capacity
limit, not a semantic difference, and it must stay visible in any acceptance claim.

## What this comparison can and cannot settle

Settled by reading both implementations: layer order, conv algebra, context path,
rope placement, norm placement, selector scalar, block row selection.

Settled since this comparison was written: sections 3, 4 and 5 are no longer
silent-wrongness paths. The loader reads those keys and refuses a checkpoint that asks
for anything the local kernels do not implement, so an unimplemented value becomes a
load failure instead of a wrong answer.

Observed, not unknown: the draft checkpoint exists on this machine and the loader
accepts it. `aminya/Qwen3.6-35B-A3B-DFlash2-GGUF` rev
`7e35f195b97eb840fe20fed6e6770f3b3ad065df`, file
`/home/kunweiz/models/dflash2-qwen36-35b-a3b/Qwen3.6-35B-A3B-DFlash2-Q4_K_M.gguf`
(314,976,448 B), whose 44 metadata keys and 96 tensors the loader reads without
refusal: six blocks, six-`true` sliding pattern, `rope.dimension_sections [64,0,0,0]`,
`target_layers [2,7,12,17,23,28,33,38]`, and no `output_multiplier`,
`input_embedding_scale` or `final_logit_softcapping`. Running the loader on that file
prints `LOADED layers=2,7,12,17,23,28,33,38 fc_bytes=18874368`, and the four synthetic
refusals (mixed layer pattern, multimodal split, partial rotation, missing key) each
throw with the message the test asserts.

Still open, and separate from the metadata: whether the draft's scores agree with
upstream. A CPU/GPU comparison of the same block reported a maximum difference of
0.1905, and no acceptance rate has been measured against the target model, so nothing
here supports a claim that the drafts are correct — only that the checkpoint's declared
semantics and the local kernels are checked against each other at load time.

## 8. The 0.1905 discrepancy — closed at the shapes measured

**Resolved on 2026-11-26, on the real Q4_K_M checkpoint and an RX 6800 (gfx1030).**
The whole-model smoke reports `max_abs_diff=0` at shape `16,8`, and the new
`herd-dflash2-operator-parity` probe reports zero for six of seven operators with
`2.38e-07` on the seventh. The 0.1905 figure was measured before the two
attention defects below were fixed, its comparison path was never recorded, and
it was never re-measured — it is stale, not an unexplained residual.

Why the two numbers differ, because reading them as a contradiction is the
mistake this section exists to prevent: the whole-model smoke compares two
orchestrations that **share** the projection, the activation and the attention
kernels — CPU-side loop versus GPU-side loop over the same device operators. Two
calls to the same kernel on the same bits return the same bits, so `0` there
means "the two orchestrations agree", not "host arithmetic equals device
arithmetic". The per-operator probe is the one that asks the second question, by
running a host `std::exp` reference against `expf` in the device kernel, and that
is where the `2.38e-07` lives. Neither number alone supports "the whole network
is bit-identical across host and device".

Evidence, reproducible with an idle device:

```
# whole forward, real checkpoint, production block shape
sudo -n -u kunweiz env ROCM_PATH=/opt/rocm/core-10.2 LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib \
    HIP_VISIBLE_DEVICES=0 DFLASH2_SMOKE_SHAPE="16,8" \
    ./build-dflash2/features/dflash2/herd-dflash2-gguf-smoke \
    /home/kunweiz/models/dflash2-qwen36-35b-a3b/Qwen3.6-35B-A3B-DFlash2-Q4_K_M.gguf
# shape 16,8  contexts=16 block=8  max_abs_diff=0
# gguf_forward_smoke: PASS hidden=2048 finite=yes repeat=bitwise

# per operator, identical inputs on both sides
./build-dflash2/features/dflash2/herd-dflash2-operator-parity
# rms_norm 1 head / 8 heads, dynamic_conv, attention (no prefix, 16, 128): max_abs=0
# swiglu: max_abs=2.38e-07, max_rel=1.20e-07  (host std::exp versus device expf)
```

What this establishes: at these shapes, six of the seven operators return the
identical float to a host reference on identical inputs, and the seventh — the
only one containing a transcendental — differs by one part in 10^7, which is the
`expf`-versus-`std::exp` gap and not a defect in the kernel's arithmetic. In the
evidence block above, `repeat=bitwise` means each side reproduced **its own**
prior result bit for bit when run twice, which is a determinism check; it is not
a claim that the two sides equal each other, and `max_abs_diff=0` is the field
that speaks to that, under the sharing caveat stated at the top of this section.
What it does not establish: that the paths agree at every possible input — a Q8_1 activation
code can still cross a boundary when an input lands within an ulp of a block
scale, and that event is input-dependent, not path-dependent, because both
sides quantize with the same kernel. Nor does the probe cover `projection`
itself: the seven cases are the two norms, the dynamic convolution, attention at
three prefix lengths and SwiGLU, and the projection is reached only through the
whole-model smoke, which exercises it with the same provider on both sides and
therefore cannot separate a kernel defect from a shared one. A projection defect
would have to be located by the quantizer-only and bypass-quantization
experiments described further down, which have not been run. The tolerance in
`gguf_forward_smoke.cpp` remains a triage threshold, not a derived bound; the
measured value is zero and the test now says so.

The analysis below is kept as the record of how the search went, including the
reading that narrowed it and the defects it found. Do not read it as an open
question.

### The earlier reading (kept)

A second, operator-by-operator read of both paths, extended to the parts section 8.1
below did not cover (RoPE placement inside the norm, the sliding-window rule, the
softmax's non-finite handling, the score's scale multiplication), found **no semantic
difference left**. Each operator is the same function on both sides:

| Operator | CPU (`attention.cpp`, `model.cpp`) | GPU (`*.hip`) | Verdict |
|---|---|---|---|
| per-head RMS | `rms_norm_heads`, sequential double sum, `1.0/sqrt(v+e)`, `float(double(p)*scale*w)` | `rms_norm_kernel`, 8 sequential elements per thread then a 256-slot binary tree, same formula and same final float rounding | same function, **different association** |
| RoPE | `pow(theta, -2.0*i/rotary_dim)`, pairs `(i, i+half)`, `cos`/`sin` in double, rotate after norm | `coord()`, identical exponent, identical pairing, folds the per-head norm into `normalized()` with the same intermediate float rounding | same function; host vs device libm |
| window | `is_causal ? q-k : \|q-k\|`, `visible = distance < W` | `dist = \|a-b\|`, `if (dist >= W) continue` | **identical** (the model passes `causal=false`, so both take the absolute rule) |
| softmax | two-pass: max over visible scores, then `exp`, then a double denominator | online: running max and sum, double accumulator, zero-weight and reset guards | same function, **different association** |
| score | `dot * (1.0/sqrt(dim))` | `dot * qscale` with `qscale = 1.0/sqrt(double(dim))` | same source expression; device `sqrt` rounding unverified |
| SwiGLU, residual add | `(g/(1+exp(-g)))*up`, `+=` | `expf`, `+=` | same |
| projection | `Projection::apply` (Q8_1 quantize, then `native_mmvq`) | the *same* `Projection::apply`, fed from device pointers rather than the host staging buffer | same kernel, same weights, same stream |

What the table establishes: for the operators it covers, both sides compute the same
function of the same inputs, so per-element divergence from association order and from
host-versus-device transcendentals is *expected* to sit at ulp scale. What it does not
establish: that the residual actually is at that scale, or that no defect lives in code
the read did not cover — the ring, the pointer handoff, a line misread. Arithmetic
cannot turn a per-element ulp difference into 0.19 on its own, so the pathway below is
one candidate; whether it is *the* pathway is a hypothesis, and treating 0.19 as
explained would assume the conclusion. This reading narrows the search; it does not
close it.

### Two places that did not compute the reference's function

`attention/src/attention_gpu.hip` had two places where the device did not compute
the reference's expression at all: `inverse_norm` used `rsqrt(v)` where the CPU
writes `1.0/std::sqrt(v)`, and the score divided by `sqrt(double(dim))` where the
CPU multiplies by `1.0/std::sqrt(double(dim))`. Both now read as the reference
reads. This is a real difference removed, not a rounding argument: `rsqrt` is
allowed several ulp of error, and the scale multiplies the whole row, so its error
moves every normalized element. Forming the reciprocal once, outside the key loop,
also keeps the score from paying for a division per key.

What the fix does not establish: that the device now agrees with the host. Writing
the same expression is not proof of the same rounding — the device square root and
division are only assumed to match the host's, and the build does not pin the
compiler's floating-point flags, so contraction or reassociation can still change
the last bits of either side.

Nor does the fix leave "exactly two" remaining differences, which an earlier draft
of this section claimed. The table above already names three classes of divergence
that survive: the association of the layer norm's sum (`rms_norm_kernel` reduces a
256-slot tree over a strided partition, `rms_norm_heads` sums sequentially), the
association of the softmax (online running max and sum versus a two-pass max and
denominator), and host-versus-device `sqrt`, `pow`, `cos`, `sin`, `exp`. Each sits
at or below the last bit of the double result, so each changes a float coordinate
only when that coordinate lies within an ulp of a midpoint — and a changed
coordinate can then move a Q8_1 block scale and re-round its 32 codes. Whether that
rare event accounts for the recorded 0.1905 is still unmeasured, and the measurement
still needs an idle device. No claim in this document is derived from a device run.

Verified: `hipcc -std=c++20 -O1 --offload-arch=gfx1030 -c
features/dflash2/forward/attention/src/attention_gpu.hip` exits 0 and writes a
32,328-byte object. Not verified: any device result, and any change to the 0.1905
figure, which cannot move without running the checkpoint forward.

### A candidate mechanism: block-scaled activation quantization

Both paths quantize every projection input with `native_quantize_q8_1`. That quantizer
is block-scaled: within each 32-element block, a scale is derived from the block's
magnitude and each element is rounded to an 8-bit code against it. A one-ulp change in
the block's largest element can change the scale, and then **all 32 codes in that block
re-round**, each by up to one level. This is one mechanism in code both paths share that
could amplify a per-element difference into a percent-level one; the comparison cannot
distinguish its effect from a defect without the measurements below.

Consequence: this analysis does not produce a tolerance. The comparison cannot resolve
below one Q8_1 level of the hidden scale, so `gguf_forward_smoke.cpp`'s
`kTolerance = 0.01` is an unjustified constant and that test's verdict on the real
checkpoint is evidence about neither path's correctness. What replaces it is not a
looser number picked to agree with 0.19 — that would assume the mechanism is the answer
— but the two measurements below, which decide whether the residual is quantization or
defect.

### No tolerance follows from this analysis

An earlier revision of this section proposed asserting
`max|ref - gpu| / max|ref| <= 2/254`, one step of the activation quantization with a
factor two for a moved block scale. **That bound is withdrawn: it was asserted, not
derived.** Neither the one step nor the factor two follows from anything in this
document; the quantization does not bound the composed error of six layers of SwiGLU and
residual addition, and choosing a bound before measuring which mechanism is at work
would let the test pass by construction. A tolerance becomes justifiable only after
measurement 1 below shows the quantizer is where the divergence enters; the honest
interim report is the absolute difference, the reference's own scale, and the fact that
no pass threshold is currently defensible.

### The experiment that would still settle it (needs an idle GPU)

Two measurements, in this order, both on identical inputs:

1. **The quantizer alone.** Feed one row to `native_quantize_q8_1` on the device and to
   an independent host implementation, and compare codes and scales. If they differ,
   the mechanism above is confirmed and nothing else needs explaining.
2. **The projection with quantization bypassed.** Compare `native_mmvq` against a
   float-weight product on the same row. That isolates the kernel from the quantizer,
   and an error above a few ulps there *would* be a real defect.

Only if both come back clean does the remaining difference belong to association order,
and then the bound above is the honest acceptance criterion.

### The prior text, kept for the record (superseded by the top of this section)

#### 8.1 The 0.1905 discrepancy — cause not established *when this text was written*

The current `gguf_forward_smoke.cpp` compares CPU orchestration and GPU
orchestration using the same `GgufMatrixProvider`. Both paths call
`Projection::apply`, which quantizes each projection input to Q8_1. Therefore
Q8_1 is not exclusive to the GPU-forward side of this smoke comparison, although
small differences in intermediate inputs can cross quantization boundaries. The
separate `gguf_cpu_smoke.cpp` uses a float-input dequantized-weight reference and
is a different comparison. The original command and output for the 0.1905
measurement are not recorded here, so its comparison path cannot be recovered
from that number alone. The earlier 1.256047 measurement used a different
quantizer and is not a bound on GPU error. A direct comparison of intermediate
GPU and CPU results on identical inputs is required to locate the difference.

The GPU attention kernel previously rounded its running value accumulator to
float after each key. It now keeps the accumulator in double and converts once
at output, closer to the CPU reference's accumulation rule, and it refuses head
dimensions above 256. Online and two-pass softmax, math library implementations
and association order still differ; matching this rounding point is not evidence
of equivalence.

`attention/tests/attention_rounding_test.cpp` compares CPU emulations on fixed
synthetic inputs with normalized Q/K and RoPE disabled. It is not a GPU test or
a bound for arbitrary inputs or the full model. A previous CPU diagnostic used
raw Q/K while the reference normalized them; those measurements are invalid.

Even an arbitrarily small change can cross a quantization boundary; no estimate
of the number of crossings or downstream amplification is established here.
The observed 0.1905 discrepancy therefore cannot yet be attributed to, or ruled
out as originating in, attention. Compare GPU and CPU intermediate operator
outputs on identical inputs, then repeat the full-model comparison. GPU runtime
validation of the revised attention kernel and draft acceptance against the
target remain outstanding.

### What a side-by-side read of the two forward paths does establish

`model.cpp:forward` and `forward_gpu.cpp:forward_gpu` were compared operator by
operator, with the call arguments, not only the operators:

- context preparation: `fc` then `rms_norm` on `context_norm` on both sides
  (`prepare_context_gpu` mirrors `norm(context, …)`);
- both norms per layer go through the same contract, `rms_norm_heads(x, rows, 1,
  hidden, weight, eps)`, so the per-head `dim` argument is the same on both sides;
- each dynamic conv uses `base[0 .. kernel*hidden)` in the "prepare" call and
  `base[kernel*hidden .. 2*kernel*hidden)` in the "finish" call. On the GPU the
  uploaded `w` buffer has capacity `2*kernel*hidden` and `Buffer::upload` copies
  its whole capacity, so `w.p + kernel*hidden` addresses the second half of the
  same parameters the CPU reads — not an out-of-bounds read of a
  `kernel*hidden` buffer;
- attention gets `(block, context ++ block)` positions, and keys and values
  concatenated as `context ++ block`, in the same order on both sides, with
  `causal = false` and the same sliding window;
- the residual add order, the silu placement and the SwiGLU order match.

What differs includes the math libraries and association order: two-pass versus
online softmax, and `1/sqrt` versus `rsqrt` for inverse RMS. These observations
do not bound accumulated error or identify the cause of the 0.1905 discrepancy.
The CPU smoke diagnostic separately decodes the checkpoint's Q4_K/Q6_K weights with the
upstream CPU dequantizer and uses float-input matrix multiplication; it does not
reproduce the GPU provider's Q8_1 activation quantization. That diagnostic must not
be conflated with `gguf_forward_smoke.cpp`, whose two forward paths share the GPU
projection provider. A controlled intermediate-output comparison on identical
inputs and matched projection semantics remains necessary.

### Non-finite attention scores

The CPU reference ignores NaN and negative-infinite scores when a finite maximum
exists. Positive infinity makes the maximum non-finite, so the entire output row
is zero; an all-negative-infinity row also has a zero denominator and yields zero.
The GPU kernel handles these score cases accordingly, but this has not yet been
verified on a device.

Scores are not the only place non-finite data enters. A key whose weight
underflowed to zero contributes nothing, and the reference skips it outright; the
kernel used to accumulate it anyway, so a non-finite value under a zero weight
became `0 * Inf = NaN` and poisoned the row while the reference stayed finite.
The kernel now skips a zero-weight key too, rescaling the accumulator only. This
is exact, not approximate: a zero weight means the maximum did not move, so the
rescale factor is exactly one. `forward/attention/tests/attention_zero_weight_test.cpp`
pins the rule without a device — it mirrors the kernel loop both ways, requires
the skipping form to match the reference, and requires the unconditional form to
be non-finite on a constructed row, so a case that stops reproducing fails.



The loader also checks `tokenizer.ggml.mask_token_id` equals `248077`, the mask
embedding hard-coded by the proposal path and present in the selected checkpoint.
A missing or different mask is refused rather than silently drafting with another token.

The refusal match covers the GGUF converter's `dflash.`-prefixed keys; unknown
nonstandard metadata spellings are not interpreted.

## 9. Production path — what is wired, and what is not

Settled by reading the pinned engine, not assumed: `--draft-model FILE` cannot
carry this checkpoint. `engine.cpp` takes that file's guess block as *this
model's own* block and requires the tensors of an MTP head
(`nextn.embed_tokens.weight` at `n_layer_`) plus a router equal to the target's
(`engine.cpp:1911-1952`). The DFlash2 checkpoint is six separate `Qwen3DFlash`
blocks over eight captured hidden states; it has no MTP tensor and no matching
router, so passing it to `--draft-model` is a load failure by design. The draft
therefore cannot enter through upstream configuration, and this feature's
guess source must be driven from `features/dflash2` itself.

Wired and tested without a GPU:

- `driver/include/dflash2/draft_session.hpp` — `DraftSource` (an interface the
  DFlash2 proposal path implements) plus `DraftSession::step()`, which joins a
  source to a `WindowDriver`. It owns the rules that a caller repeating the loop
  would get wrong: a guess is cut to the rows the context has left, no guess is
  requested when there is no room, an empty proposal is the ordinary
  one-token-at-a-time path rather than an error, capacity above the seven
  guesses one window accepts is refused at construction, and a poisoned
  binding stops instead of guessing again.
- `driver/tests/draft_session_test.cpp` — six cases over the real
  `WindowDriver`, all passing (`ctest -R herd.dflash2_draft_session`).

Not wired, in the order production needs them:

1. **Context capture.** Every step needs the target's eight captured hidden
   states (`target_layers {2,7,12,17,23,28,33,38}`, 8×2048 floats ≈ 64 KiB per
   token row).

   The diagnostic seam is `Qwen35::layer_tail`, but it is not a
   settled production capture point. `nm --defined-only
   build/upstream/strata-poly` names it:

   ```
   00000000011cd4b0 T _ZN6strata4poly6Qwen3510layer_tailERNS0_5LayerEii
   ```

   `strata::poly::Qwen35::layer_tail(strata::poly::Layer&, int, int)`, global
   text, out of line, in the shipped binary. `src/poly/qwen35.hpp:15` declares
   `class Qwen35 final : public Engine` and `:43` declares
   `void layer_tail(Layer& L, int il, int n) override;`, so the loop reaches it
   through the vtable slot that holds this address; an inline patch at the
   symbol is reached by every call in the real path
   (`engine.cpp:7313,7456,7717,7789,7917,7923,8226,8261`). Graph replay can
   bypass host calls, so these call sites alone do not establish live capture.

   The cost is bounded: 8 taps × 2048 floats = 64 KiB per token row of
   device-to-device copy plus eight extra launches per token. At the AGENTS
   baseline of 84 tok/s that is ≈ 5.4 MB/s, nothing against 512 GB/s.

   `taps/src/engine_capture.cpp` cannot become that seam, and the reason is
   ownership rather than the hook. It memsets a status word, calls
   `hipStreamSynchronize`, and refuses `opt_.graphs`, `split_`, `halves_`,
   `win_ != 0` and `recording_`: correct for a diagnostic that owns the engine
   alone, impossible inside a live server loop that shares the stream with
   concurrent sequences. A production capture must be the passive shape instead:
   copy `r_` to a device ring when armed, enqueue only, never synchronize, never
   throw out of the layer tail, and no-op when disarmed — with the arming rule
   (epoch, layer mask, position window) carrying every decision, since the tail
   itself cannot report an error to the caller.

   That passive TU now exists in its decision half:
   `taps/include/dflash2/passive_capture.hpp` and `taps/src/passive_capture.cpp`
   hold what the tail is allowed to decide. `reserve(tap, position, epoch)`
   returns a row address and a tag address, or nothing, and it allocates, throws
   and waits for nothing; `arm` refuses a zero epoch, an empty window, a mask
   with no layer in `1..taps`, and a layout it cannot write, and a refusal leaves
   the previous arm in force instead of silently capturing nothing. The owner
   must serialize arm/disarm with all readers and coordinate pending writes and
   buffer lifetime; atomic fields do not supply a coherent concurrent snapshot.
   `tap_prefix.cpp` reads exactly that
   ring, one tag per tap, so a row becomes history only when all eight tags name
   it. `herd.dflash2_passive_capture` pins every one of those rules on the host,
   with no device attached.

   Checked against the pinned tree, and one part of the earlier plan was wrong:
   `Qwen35::layer_tail` does exactly one thing — `axpy(fo_, 1.f, r_, n*n_embd_,
   true, st_)` (`qwen35.cpp:1507`), i.e. it adds the MLP output projection into
   the residual. At its **entry** `r_` is the layer input plus the attention
   output, missing the MLP output; at its **exit** `r_` is the layer's output,
   which is the `hidden_states[il + 1]` DFlash2 wants. A capture taken at the
   entry therefore hands the drafter half a layer, silently. The hook must call
   the original tail first and read `r_` afterwards.
   `prefetch_layer` runs before a layer head even when that head is replayed;
   it may be a capture point for an earlier completed layer, but its row and
   tap mapping remain to be verified. Do not assume `output_rows` corresponds
   to target layer 38. Replay is the third constraint: `engine.cpp:7312` records the
   tail into a HIP graph and replays it without running host logic, so a capture
   armed under replay writes whatever the recording covered — capture is only
   reliable with replay off, and `reserve` cannot see the difference.
   `Engine::drafts()` is `draft_ || (block_guess_ && all_cached())`
   (`engine.hpp:380`) with `all_cached()` = `cached_ == n_moe_ * n_expert_`
   (`:673`), so the AGENTS batch-2 baseline (10179/10240 resident) cannot enter
   that path at all; only a fully resident configuration can. That gate binds the
   engine's own guess block, not a window: `Engine::window` (`engine.cpp:8767`)
   checks only `1 <= t <= opt_.window` before `run`, so `EngineWindow` submits
   windows under the batch-2 baseline as well. And the GGUF's
   `target_layers {2,7,12,17,23,28,33,38}` are hidden-state ordinals (embedding
   = 0), i.e. zero-based target layers {1,6,11,16,22,27,32,37}; the engine's
   final hidden is the last layer's output (layer 39 in a 40-layer model) and
   must not be relabelled as "layer 38".

   The experimental copy half, `taps/src/tail_seam.hip`, calls the original
   tail before reading `r_`, then enqueues a device copy and a tag for each
   reserved row. It binds one Qwen35 engine and refuses graph-enabled, split,
   halved and step execution, whose row-to-position mapping is not established.
   In a supported contiguous eval/window call `pos_` is the first row position.
   A missing trampoline, unsupported armed state, or immediately reported HIP
   enqueue error aborts rather than silently producing an invalid tag. Device
   errors can also arise asynchronously: the owner must check stream completion
   before consuming tags. Bind, arm and tail operations must be externally
   serialized; the stream must be drained before storage is reused or freed.
   This code is not installed and has not been device-validated. The diagnostic
   and experimental adapters export the same trampoline symbols; a final product
   must explicitly select exactly one, not rely on static archive resolution to
   diagnose conflicting adapters.

   Still outstanding: a seam installer, a serving caller, support for graph
   replay and batched step scheduling, and device numerical verification.
2. **A `DraftSource` over the real checkpoint.** `GgufDraftSource` exists,
   but has no production caller. Its proposal path is synchronous and uncached.
   The GPU forward it depends on (`herd_dflash2_forward_gpu`) has been checked
   against the host reference on the real checkpoint — the stale 0.1905 residual
   is closed at the shapes measured in section 8 — but it has **not** been
   checked against the Sage-A1.5 target: no draft-versus-target agreement exists
   yet, which is item 3.
3. **Numeric acceptance.** No acceptance rate has been measured against
   Sage-A1.5, and `block_size` is capped at 8 rows where upstream uses 16. Until
   an acceptance rate and a draft-versus-target token agreement exist, the
   feature's verdict is "loads and proposes", not "drafts correctly".

The single-card constraint is separate and unchanged: a window for a 30B-class
target costs a re-evaluation of the anchor plus guesses, so this feature's
acceptance case must be a 512-token, 511-interval run against the same baseline
the AGENTS file pins, on an idle GPU. The GPU was not idle during this work
(the Sage service's run was in progress), so no device run was made.

