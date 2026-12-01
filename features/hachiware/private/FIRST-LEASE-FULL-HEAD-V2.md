# First accepted lease, full-head CPU diagnostic (V2)

The comparison is a host-only composition, exercised by a separate
private native observer. No shipped source includes it; it does not
change the V1 image, receipt, source, quality thresholds, or cache publication.

Call synchronously on the accepting CaptureBridge owner after completion and
commit, before revoke. The provenance guard from the private V1 helper checks
the live ticket, observed native split RoPE, GQA and matched anchor query.
Scope is fixed: accepted lease [0,57), query 7, causal support [0,8), layer 39,
Q head 9 / KV head 1, D256, scale 1/16 and ranks 1 and 8. The caller must still
independently establish ordinary causal routing and supplied model/rotary
identity. Committed positions 8–56 are not fitted or scored. Refusal on either
rank means no report. The live bridge and ticket cannot be mutated by another
owner during capture or host calculation.

For each rank use the *same* eight captured full-width rows:

- Native-domain CPU reference uses captured post-rotation K and Q, and
  original V. It is not the actual packed/native mixed output.
- K-only fits the normalized **pre**-rotation rows, rotates reconstructed K
  once at its original absolute position, and mixes original V.
- V-only uses unchanged exact CPU scores and independently reconstructed V.
- Joined uses those same reconstructed K scores and V rows.

For each comparison, report the observed TV of the two CPU weight vectors,
max absolute mixed-output delta over D256, its first maximizing coordinate
(or none on equality), and the output L2 delta. Weight TV is an observed
number, not V1's TV upper bound. These are three comparisons to a common
reference, not an additive attribution: the K-only and V-only differences
can reinforce or cancel in the joined arm. They are not acceptance numbers,
performance or a claim about a compressed bank, packed parity or logits.

The focused CPU test uses two captured matrices with rank eight and dominant
low-rank directions. At rank one the V-only arm changes channel 7 while TV
remains zero; the independent K-only arm changes the score weights. At rank
eight the joined result returns to reference within an a priori synthetic
roundoff tolerance. Mutating the committed suffix, including changing the
Q vector at the lease frontier, cannot change any of the three q7 metrics.
A pending or revoked completion, fabricated serial and unsupported rotary
axes all refuse. No bank is created.

## Separate native-candidate staging and receipt

`stage_first_lease_v2.py NEW_PRIVATE_DIR` reads V1 replay/observer sources
and admits their three exact SHA-256 pins. It creates a separate replay TU
exclusively; nothing in the V1 tree is edited. Generated changes are scoped
to the diagnostic payload, CLI admission and output line. The source retains
the V1 first-lease route and text/rotary/profile checks before calling the V2
composition on the live accepted and completed ticket, and retains the
original native call/output schedule. The same unmodified observer TU is
compiled with `HERD_HACHI_PRIVATE_FIRST_LEASE_DIAG`; it invokes the callback
before detach/revoke and retires original publication normally even if the
callback refuses. Neither a factorized bank nor a replacement is introduced.

Use a fresh private relink plan based on the separately verified V1 link:
add `-Ifeatures/hachiware/private`, replace only the replay main input
with the generated absolute TU, give the image the distinct name
`herd-hachi-capture-first-lease-v2`, and update the preflight CLI spelling.
Recheck binary, source, native, hook and stage-plan pins independently.
The CPU preflight verifies two untouched targets, zero installed hooks,
identity/empty fixture refusal and output freshness. Model execution is a
separate step on an authorized idle GPU only, with the same independently
qualified model, matching native expert placement and the exact exposed
V1 fixture. The diagnostic CLI requires
`--first-lease-v2-model-sha VERIFIED_SHA --model MODEL --prompt PROMPT_CSV --forced FORCED_CSV --out FRESH_OUTPUT`.
No archived artifact is converted to V2. The CPU-only check is:

```sh
python3 -B features/hachiware/private/check_first_lease_v2.py \
  --stdout NATIVE_STDOUT --stderr NATIVE_STDERR --logits ORIGINAL_LOGITS \
  --prompt PROMPT_CSV --forced FORCED_CSV --exit-file NATIVE_EXIT \
  --expected-experts 9200 --independently-verified-model-sha256 VERIFIED_SHA
```

The receipt verifies transcript structure, fixed two ranks and six arms,
full-head metric relationships, rotary/model/schedule metadata and all 33
finite native logit rows. Separately pin the actual process, artifacts,
matched original logits and expert placement. The checker cannot derive
the live V2 metrics independently from the logits and cannot attest GPU
execution, improve quality gates, or verify packed attention parity. The
CPU fixture covers malformed metadata, incorrect norms/TV/channel, wrong
model/rotary/schedule and exclusive source generation.

## Observed frozen fixture result

The independently verified private run used the existing exposed short
fixture and produced the same 33 original logit rows byte for byte.
At rank 1, K-only observed weight TV was 0.337085 and output L2 was 2.83791.
V-only TV was zero but output L2 was 5.08080, about 1.79 times K-only on this
query. Joined output L2 was 5.08347 and its max absolute delta was 2.77815
at channel 178. The V1 single-coordinate bound was at channel 255 and
does not bound channel 178. Rank 8 joined max absolute delta was
2.59821e-8; eight fitted rows here are not evidence of useful rank-8
compression on a longer context.

If p and p' are exact and fitted-K attention weights and V and V' are
their exact and fitted value rows, then the joined delta is
`(p'-p)V + p(V'-V) + (p'-p)(V'-V)`. The first two are the independently
observed K-only and V-only contrasts. The extra term and signs cannot be
recovered from the archived max/L2 summaries, so this result is not a
percentage causal attribution. No additional run is needed to establish
the TV-zero blind spot. The private result is neither packed attention
parity nor an enabled route, bank, quality or performance acceptance.

If an interaction question matters in a future already-needed diagnostic,
its real-arithmetic norm is bounded by weight TV times the diameter of the
rowwise V-error vectors. The positive and negative parts of p'−p each have
mass TV. After division by TV, the interaction is a difference of two
convex mixtures of those error rows; the distance of two convex mixtures
cannot exceed their diameter. A constant V-error vector also cancels.
For two scalar rows, p=(0.5,0.5), p'=(0.25,0.75), V=(0,2), V'=(2,0)
give control/K-only/V-only/joined = 1/1.5/1/0.5. The interaction is −1,
attaining TV×diameter=0.25×4; V-only being exact does not prevent reversal
of the K-only signed error. This is an arithmetic counterexample, not a
claim about the measured fit. The current host helper has the operands
but returns only reduced norms. A future needed diagnostic can compute
the signed interaction from those operands before reduction, without
changing this receipt or replaying it to fill an optional field.
