# Before reading q400 metrics

An independent host-side transcript checker, not the running pair's
parser: `stage3_q400_support_audit.py` reconstructs q400 support from
absolute causal geometry and the fixed Stage2 policy before considering
any numeric metric. It requires READY → single OBS → DONE for the
observer and READY → DONE only for the matched control. It rejects
prefixed/nested marker lines, duplicate fields, future/padded tails,
wrong scope/order, absence of mandatory sink/current, and spurious
forced captures. Synthetic logs only were read for this work.
The checker intentionally never treats a transcript as proof of actual
bytes, executed support, or ranking: examples with a forged metric can
pass this structural precheck and must still fail the unchanged run
validator. Use both scope evidence and the real verified executable,
lineage, output, exits and stream capture contracts. A forged transcript
cannot be excluded merely by another parser.

For [384,512) and q400, allowed support is 0/1/3 or 0/2/3; possible
omissions are exactly [128,256) or [256,384). Straddling the earlier
q383/q384 boundary inside a single staged tile is a useful sanity
check: q383 admits no omission (3/3), q384 admits exactly one omitted
full historical block (3/4) and includes current row 384 only. This is
a geometry check, not a proof that the reported optional winner was
ranked highest; that would require authoritative same-layer historical
inputs and replay of the exact Stage2 ranking. At q400 the selected
spans are *hypothetical retained support*: the original output is dense.
No replacement ran even if the original logits are bit-identical.

**Interpretation.** The actual pinned staged branch has one physical
key block [0,512), with only [0,401) visible. Native split-attend,
multi-sequence/ring paths and forced are outside this scope. The
native-vs-CPU-full difference mixes declared staged half arithmetic,
GEMM/reduction and ideal decoded Q8 dot/softmax differences; it is not
within-block omitted-mass loss. There is no inter-key-block rescale in
this q400 schedule, and earlier split same-support examples do not
explain a q400 residual. Kept-vs-CPU-full uses the same ideal Q and
decoded K/V and isolates support loss in that model. Omitted mass can
explain an ideal dense–kept change through
`A−K=m(D−K)` but it does not bound native arithmetic or prove small
native replacement loss. Both observations are pre-gate; unchanged
full native logits certify observer noninterference only on this run.

**Before attempting limited replacement.** Keep default off. Require
a separately immutable, independently tested destination and typed
same-live-domain binding across Stage1 selection, actual dispatch and
read/publish; canonical mandatory support, true absolute horizons and
future/forced/protected rejection stay structural prerequisites. Prove
no modification before validated private completion and tests covering
all-output atomicity, stream/lease expiration and exact native
fallback/pass-through; observation alone does not establish any
fallback. Match genuine native-staged arithmetic on identical support
separately from support loss; independently compare the limited
replacement end-to-end under the already prescribed quality gates,
with original controls, more causal positions and distinct contexts.
No new threshold, routing decision, enablement or speed claim here.
