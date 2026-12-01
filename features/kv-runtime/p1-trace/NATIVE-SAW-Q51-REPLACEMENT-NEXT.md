# Next private native-use proof after the detached q51 result

The existing real q51 acquisition proves one physical KV head's source
packing, one Q15 contraction at two frontiers, and unchanged original
logits. It cannot authorize a live read: its receiver accepts only a
committed epoch ending at 52, which is not yet attained when the
original q51 projection consumes its attention. Do not run that observer
again or relabel a committed receipt as a prepared one.

## Exact narrow entry: select the whole projection input

The pinned qwen35 object
`46ffa009dc60c57ff9c6d9a1a75e699eddfd98137c0436d3166d04fe80adad02`
contains ordinary `Qwen35::attn` at 0x9f80, size 0xa97. For the
existing no-graph/no-ring/no-alternate-kernel profile and singleton
layer-39 q51, its small-n stock Q8 `attend` relocation is at 0xa929.
The original in-place `mul_sigmoid(att_,qg_+256,256,16,512,false,st_)`
relocation is at 0xa2b7; its immediately following real output
projection `Engine::lin(B.wo,att_,ao_,1,nullptr,0)` relocation is
at 0xa2df. qwen35 imports
`_ZN6strata4poly6Engine3linERKNS0_3DevEPKfPfiPKvi` externally. The
same object also has other `lin` calls, including Q projection
(0xa02f), so a wrapper around the symbol without exact stage and
arguments is incorrect.

A separate opt-in private image can wrap that one symbol while
retaining the existing `attn`/original-store observer seams and
the original stock attention and gate. Require a live, exactly
once active layer-39 original attention invocation, ordinary q51
singleton at position 51, exact paired store completion, same
engine/base `Engine` identity and owning stream/device, exact block
and `&B.wo`, `x==q.att_`, `y==q.ao_`, `n==1`,
`xq==nullptr`, `xq_stride==0` and accepted q51 profile. All other
calls must forward the exact original arguments once; unexpected
duplicate/near-miss in the armed slot rejects the observation. Verify
linked disassembly routes the exact projection to the wrapper and
wrapper to the real symbol. No global `q.att_` pointer rebinding or
in-place candidate copy into stock `att_`; neither is needed.

Use disjoint private backing for a whole 16×256 FP32 row and its gate.
All 16 Q heads come from the current native post-RoPE Q rows before
reuse, with the actual GQA mapping Q0–7→KV0 and Q8–15→KV1. Obtain both
physical planes from the same row mapping, layer, arena and live lease;
as many as sixteen independent vectors may share one tile decode, but
no vector may be synthesized from the archived Q15 or from another head.
Keep a per-query-head status, exact valid frontier, and finite complete
write proof. Stage the full row before calling the real gate on the
private candidate with the unchanged stock gate source and owning
stream. The live stock gate has already produced the intact fallback
row. Retire the candidate gate, check all 4096 entries and recheck the
same exact control/owner/lease before giving its input pointer to
`__real_Engine::lin` exactly once with the original live `ao_`
destination. The original gated row must remain untouched for fallback.

## Structural prerequisite: pre-use authorization is not transaction commit

After the layer-39 original-store call, all ten layer captures have
occurred in order. The existing `NativeSawCapture::capture` validates
the lease only after all ten encoder receipts report success and
retirement. Therefore `prepare()` can admit this exact private
self-read at q51 with prior committed [0,51) and staged [51,52);
`TiledRead::visit_prepared` is the selected geometry authority. It
limits visibility to q+1, and rechecks the exact reservation and
revision. A new prepared receiver or bounded adapter must hold that
proof through tile materialization, candidate gate and selection;
a copied descriptor or the post-eval q51 acceptance cannot substitute
for it. The external serialized borrow retains all arena/workspaces
until actual last-use retirement. A valid prepared view neither makes
row 51 public nor turns the later `publish` into optional bookkeeping.

Selection precedes the live projection: any *known retired* candidate
failure, wrong head identity, nonfinite output, invalid/stale lease or
forced late rejection **before** the real projection chooses the intact
original gated row. If candidate work or gate retirement is unknown,
the private process must abort without releasing possibly in-flight
backing; do not execute a fallback concurrently. Once the real
projection can have touched live `ao_`, an enqueue/stream failure,
a changed epoch, wrong returned endpoint or rejected eval is
terminal/incomplete. It is not safe to rerun stock projection or
assume that the rest of the model did not consume a partial live result.
A genuine after-consumption rollback would require a separately proven
full eval checkpoint including all changed model state and is out of
scope. Native accepted exact 52 and completed fence, then host ledger
commit, are required before exposing output/sidecar; even after the
private replacement emits no output on failed accept, do not claim live
rollback. Drain or quarantine candidate input through its actual
projection last use, not the earlier candidate-gate completion.

## First useful combined observation, only after structural preflight

One short diag arm can share one model load and one q51 prepared snapshot:
capture the complete row's 16 candidate controls, use an independent
same-packed oracle per query head and per-head terminal receipts, and
evaluate a deliberately late pre-selection fault against disjoint
staging before the only live projection chooses its input. Capture
a precise dispatch record identifying the decision, the candidate and
original backing, and exactly one stock output projection. Initial 32
unchanged logit rows are compared byte-for-byte with the pinned archive;
the final model row is compared as candidate output, not required to
equal the stock archived final row. Archive the 33 complete native-route
logits separately from candidate-only downstream output when using a
stock-output shadow. Only the final phase's chosen mode changes; no
cap, profile, long-context, or other feature changes.

One q51 eval contains one real output projection, so a simulated
rejected fork plus actual accepted projection cannot establish
**actual** fallback dispatch equivalence. If both actual dispatches
become required, first use tiny fixed CPU tests to validate pointer
selection × lease freshness × completion, and only add the missing
actual arm when the claim needs it. Do not secretly add a second
projection with the same live destination to reduce launches. This
document is a bounded private seam design and static observation, not
authority to run a native replacement, publish to serving, or claim
formal quality/performance.

## Implemented, scoped CPU admission

`Q51PreparedProjection` now uses the real `NativeSawCapture`/
`SequenceLedger` capability for exactly [51,52), not merely a
successfully clipped prefix. It captures the nonzero lease id, walks
both physical groups (seven tiles each), and revalidates that live
prepared view before a complete 4096-cell host readback and all sixteen
per-head terminal receipts can select the private row. Exact owner,
block, projection identity and caller-verified disjoint allocation
bindings are carried separately. A completion from another lease,
even at the same frontier, provides no proof that this attempt drained.
Unknown/wrong-identity completion is terminal, not a fallback grant.

The returned selection is irrevocably consumed before the caller can
enqueue its one projection; a repeated exact request poisons the
selection. Known retired invalid/stale candidate work can choose
stock before this point. The finish API also checks the actual capture
ledger's next revision and endpoint, so a returned endpoint struct on
its own cannot complete the transaction. A single focused O2+UBSan
fixture checks row-completeness × lease freshness, same-frontier renewal,
wrong width and reservation, unvalidated work, duplicate dispatch,
unknown retirement, and the false returned acceptance. Neither bridge
nor committed receiver route changed. This model has mocked capture
completion only and does not itself prove HIP allocations, fenced
work, current native arguments, or authorize a launch.

## Compile-qualified prepared receiver

`stage_q51_prepared_device` now claims exactly one operation from the live
projection gate. It validates all declared ranges against actual device
allocations, visits the two seven-tile physical groups, decodes each K tile
once and reuses it for the correct group of eight native Q heads on the
same uncaptured owner stream. Sixteen separate summaries must report
exactly 52 rows; it retains a finite 4096-cell pre-gate readback and
per-head status before running the existing stock gate with original
`qg_` data on the private destination only. Gated host readback and
current lease are checked again before offering the candidate. All checked
submission failures are retired, wrong-operation receipts cannot grant
fallback, and unknown retirement aborts without freeing pending buffers.
The stock projection/live output are not touched by this receiver.

Compile-only on the pinned ROCm gfx1030 target and the updated focused
CPU projection test are the evidence here. The committed detached
receiver was not changed. The next gate is a separate pinned native
`Engine::lin` wrapper/driver with exact active call-site admission,
argument and candidate lifetime checks through actual projection
retirement. No native model or device run is needed to establish that
link/interface, and no existing q51 observer should be repeated.

## Exact private projection wrapper, statically linked

`stage_q51_prepared_driver.py` stages the separately pinned driver and
`native_saw_q51_lin_wrapper` links the one exact native `Engine::lin`
ABI. The new image SHA-256 is
`cb10982f7a13b709e056006c3932b7cdfa9d64f66984c344e3277fffd947bd60`.
Its actual linked ordinary Qwen35 gate call is at 0x121c076 and the
following projection calls the wrapper at 0x121c09e. The wrapper has
one direct tail to the real native lin at 0x115527d. Original stock
gate symbol and all original pinned operands were retained; previous
combined/stock executables and dynamic tag/interpreter set were
unchanged. This is a static link observation, not loaded-library
provenance.

In the new image only `--prepared-out` or `--prepared-fallback-out`
arms the scoped selector. Both are disabled just by omitting those
private modes; unrelated lin calls preserve their original arguments.
The force-reject arm rejects only after valid complete candidate work
has retired, not by fabricating evidence of failure. Once the exact
projection selects, the candidate's isolated backing is held until
the bridge returns from its verified owner-stream endpoint fence
and actual ledger commit. Unwinding with unproved last use
terminates without freeing that backing; there is no retry.

The linked image was not executed. Before its first admitted device arm,
wire the independently custody-bound full 16Q/2KV pre-gate numerical
receipt, preserving original fixture/model/run identity and the archived
first 32 logit rows. The current image emits only the reported exact
choice and complete logits, which cannot attest the pre-gate numerical
rows. Document and approve a fixed threshold outside the producer
before comparing candidate values, and treat alpha/version/runtime
identity and structural failures separately from approximation.

## Portable version-1 full-row evidence

The private receiver now records the real 16×D256 q51 query, the 16
native gate rows read at stride 512, and both exact packed KV groups
at the acquired prepared lease. Each packed copy uses independent
absolute arena-plane arithmetic, not the consumer's tile descriptors.
Those copies share the first existing owner-stream drain; no extra
model action or fence. The existing contractions, per-head terminal
receipts and pre-/post-gate buffers supply the two observed output
matrices. This evidence checks two packed consumer groups, not
independent FP32 source-to-packed regeneration for both groups.

After real ledger/projection acceptance and charged candidate last-use
retirement, the native driver flushes/fences/closes its original logits
before creating `FRESH_LOGITS.q51-prepared.bin` exclusively. It checks
extent and ordinary inode, fsyncs and closes before logging the sidecar
and chosen route. Nonzero or missing terminal exit leaves any partial
file inadmissible. No pointer value is serialized. The portable binary
size is 108,072 B: magic `SAWQ51P1`, then 12 LE unsigned i64 values
(route 1 candidate or 2 actual forced safe rejection, layer39, pos51,
end52, Q16, KV2, D256, expected lease34, layout1, prepared rev33,
accepted rev34, exactly one selected projection). Payload is Q
f32[16,256], gate input f32[16,256], both KV groups in physical order
(each K codes/scales, V codes/scales at packed row sizes
128/8/256/16), observed pre-gate f32[16,256], then observed gated
f32[16,256]. Numeric arrays are explicitly LE, packed planes retain
original representation.

The offline checker requires externally obtained exact SHA pins for
sidecar/log/current logits and archived control, reads stable bounded
snapshots, and checks route markers and header. It independently compares
all sixteen local contractions via the already used FP64 packed oracle
with 8:1 grouping, and the two separate gate/merge errors against the
previously fixed diagnostic bound. First 32 logits must match the
archived native path; only an explicitly forced-reject arm must also
match the final row. Candidate final equality is reported, not required.
This checker does not grant external process, model, or library identity.
Those are required at launch and after actual successful child exit.
Do not present cross-image archive reuse as same-image evidence.

One actual live `Engine::lin` has one decided input and writes native
`ao_`. After projection and native eval it is invalid to retry into the
same state to claim the other route. Candidate, full diagnostics and a
simulated pre-selection reject can share one setup, but actual fallback
dispatch cannot be certified from that success; if required, run only the
missing explicit fallback arm later using the same archived control. No
second projector or engine replay inside one already advanced transaction.

The sidecar-capable frozen candidate is now independently linked,
replacing only the already compiled driver, wrapper and prepared-device
objects in the prior pinned recipe. Its SHA-256 is
`399efba713e61e5d1db0590960554c3221168b4acb67da39c9a8e6ae71d04edc`;
ordered dynamic tags, interpreter, exact gate-then-wrapper and single
real-lin tail all passed static checks. CPU-only custody preflight
verified the executable through a no-follow descriptor, full archived
32,778,240 B control SHA and receipt, independent checker dependency
pins, regular model opened descriptor against pinned historical
nanosecond stamps, and a new private empty output location. It did not
execute the image or read model bytes. Those descriptors were closed
after inspection: fresh launch revalidation and independent GPU
lock/PCI/idle admission still apply. Use the candidate mode only
for the first new question; actual forced fallback remains a separate
complementary arm only if evidence of that actual branch becomes
necessary. No post-projection fallback can be tested safely by
retrying a live row in the same native transaction.

## Observed private candidate and final-row diagnostic

One candidate-only observer was admitted at 2026-12-01 00:11:13 UTC
on PCI 0000:07:00.0 (101,986,304 B prelaunch occupancy) with the
independently pinned sidecar-capable image. No fresh native, forced
fallback, detached, whole-model hash, or formal run was performed.
Observer, checker, and collecting wrapper all exited zero. The 25-entry
terminal manifest verified; SHA-256
`e7f032f932590a621a624696c3d6bc22e7aafc397de7fe283c895cc57616d783`.
The independently stable-clocked sidecar SHA is
`d640afe648c360e67572bd9104a10bb8eac3efb997ba2cd6161c00425ad1dec6`;
the complete 33-row candidate logits SHA is
`2e55d9f93d5904d0784f3e306798168c7e703ab55a45a9e72a6b0635fbb2f736`.

All sixteen query heads / two distinct captured packed KV groups and
the gate passed the fixed offline bound; worst merge absolute error
was 3.872842953e-7 (Q8), gate 1.419244176e-7 (Q14), zero outside.
Q15 and the complete four-plane KV1 bytes independently match the
earlier detached evidence exactly. The first 32 logit rows match the
pinned archived native control byte-for-byte; only the q51 candidate
row differs. Using just those two existing final rows over the full
248,320 vocabulary, max-shifted FP64 log-sum-exp gives KL(stock‖candidate)
5.1964079405e-5 nats and reverse KL 5.3214739014e-5 nats. Both top-1
tokens are 15771 (rank 1 in both); their softmax probabilities are
0.98107017 and 0.97964987 respectively. Maximum absolute logit delta
is 0.1296348572 at token 436 and RMS 0.0244857438. Final-row stock and
candidate hashes:
`8017e038e4b82c9d5ea0a80c8ea88e83c85968af9ca7bb3dad46c04084b205e1`
and `5acaf334ecec2ced49eb16172dd2a4fd6b3b893dd71f412af6e77d3e0a921eec`.
These are descriptive one-row comparisons to a cross-image archive,
not formal model quality, fallback or performance acceptance; no new
numerical threshold was introduced.

Next, require a single complementary force-reject arm only before
claiming or relying on real native fallback at this seam. Host
selection tests cannot independently witness the live wrapper's native
input pointer, exact single projection and unchanged complete native
output following a known-retired late rejection. Reuse this candidate's
pinned image, the old native archive and the same fixed fixture; the
missing force-reject path alone is sufficient, with byte identity on
all 33 logits and exact accepted route/sidecar. If continuing isolated
candidate development without a runtime fallback claim, defer this
complementary arm. For any later real integration with fallback enabled,
qualify it before formal scale, not by retrying an already mutated eval.

## Queued fallback scope, no device approval implied

`native_saw_q51_fallback_queue.py` is a CPU-only readiness gate for
the sole missing forced fallback. It checks the published prepared
candidate image, the already adjudicated candidate receipt (not a
candidate rerun), the archived successful native 33-row control, the
independent checker pins, and a new empty private output path. The
prior model SHA is eligible only after an opened regular descriptor's
exact device/inode/size/mtime_ns/ctime_ns matches the archived observer
and unchanging full-stream records. It does not read any model bytes,
create a model process, call HIP, or take GPU admission.

A later explicitly coordinated launch, after a fresh identity and safe
lock/PCI/VRAM admission, runs exactly `--prepared-fallback-out`
against that same image and custody plan. Only the new fallback arm
needs a fresh process. Require actual exit zero, exact
`route=native-forced-reject` and LE sidecar route 2, single accepted
projection and endpoint 52, fixed 16-head/2-KV pre-/post-gate checks,
stable after-wait artifacts, and every one of the 33 raw logits exactly
equal to the archived cross-image native control. The injection occurs
only after the candidate's otherwise valid work has genuinely retired,
before the one real output projection consumes an input. It validates
selecting the untouched original gate input under that kind of
legitimate rejection, not an actual failed/unknown fence, a failure
after projection, or rollback of live native state. Uncertain
retirement is terminal and must not fall back; do not inject it into
this real runner or submit a second projection on the same eval.

## Observed complementary actual forced fallback

Exactly one missing fallback arm was admitted at 2026-12-01 00:14:49 UTC
on PCI 0000:07:00.0 (102,027,264 B prelaunch occupancy). The supervisor
executed the pinned binary through its inherited exact image descriptor
and held the private GPU lock through the direct child wait. It
requalified the prior model descriptor without rereading model bytes.
The child, offline checker and supervising wrapper exited zero. All 21
terminal manifest entries verified; SHA-256
`a04aefc7f327cce458627511437998e6a8a943d956edce119ba18f8397b7e789`.

Actual route `native-forced-reject` (versioned sidecar route 2), exactly
one selected native projection, and accepted endpoint 52 were bound
to the same observer. The 16-head merge and gate checks had zero
out-of-bound coordinates. The 108,072-byte sidecar SHA-256 is
`fcee590008f3aaa2f323632c7583a4bec31e004fb2e6127a9a3aaa41f189fd29`;
it is byte-identical to the candidate sidecar except for the exact
route field. Every one of the 33 logits matches the archived
cross-image native output, SHA-256
`73f317922b073cb478d77ecb902b1fa46365da2febce05fc02df2a8fb863b156`.
Neither the prior candidate nor the native control was repeated.
The exercised edge is a valid, already-retired candidate deliberately
rejected before projection. It establishes neither fallback with
unknown/failed synchronization nor rollback after any live projection.
