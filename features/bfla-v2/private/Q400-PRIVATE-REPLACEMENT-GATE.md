# q400 observation and next private gate

Source: the independently checked V2 observer sidecar SHA-256
`94736df3f18f80e052612f635c43e497fd00394b2bac13cc11cb79743f2a26f3`
(16 equal-width heads, layer 3, q400). Archived original logits stayed
byte-exact against the legacy comparator; strict historical same-run
provenance was not established. Native replacement was off.

This one sample omitted block 1, [128,256), from causal [0,401).
Same-packed Q8, kept-minus-full pre-gate aggregate RMS was 0.0223384
and max absolute difference 0.179982. Head 2 had greatest RMS
(0.0397806, omitted mass 0.354189); head 7 had greatest channel
difference (channel 91, 0.179982; RMS 0.0385579, mass 0.297606).
Together heads 2 and 7 account for 38.44% of squared error across the
16 equal-width heads. Adding head 8 (RMS 0.0285767, mass 0.104893)
brings this to 48.67%. Head 8 ranks ninth in omitted mass but third
in RMS: omitted mass by itself does not rank effect. This is measured
approximation at one pre-gate row, not a layout error, tolerance
decision, post-gate/logit drift, or a policy retuning rule. Native vs
CPU-full is a separate comparison (RMS 0.000058804, max 0.000648245);
do not subtract these metrics or infer bit parity for a replacement.

Smallest next gate: a host-only, private q400 row-publication contract
using the verified call shape of `Session::gate` /
`NativeCapture::original_gate`, not modifications to either existing
observer. The native reader already precedes
`mul_sigmoid(att_,qg_+256,256,128*16,512,false,st_)` and native WO
follows it. The only proposed future publication is exactly one
16×256 f32 row, offset `(400-384)*16*256` f32 elements in `att_`,
from detached tentative scratch into that row just before exactly one
original full-tile gate call on the same stream. Never overwrite the
full tile, gates, Q, or KV. No short/decode/reroute or token change.

Host gate should check prompt phase, exact layer/pos/rows/query,
scope identity/revision and completed store, causal horizon 401,
native GQA map (h/8), extent/disjointness and finite candidate before
the modeled publication. Test per-row sentinel preservation,
wrong scope vs wrong candidate, duplicate/reentrant calls, ordered
publish-before-gate, and publication/gate failure. An unadmitted
observation is terminal; a rejected candidate may choose untouched
dense only *before* any publish; after a copy/API/gate failure there
is no proven rollback or retry. Observe existing outputs, don't
recapture optional full tensors. Existing synthetic HIP witness
accepts synthetic backing; it is not yet a qualified live producer
and should not be wired to the engine by this host gate.

## Implemented CPU selection (supersedes in-place proposal above)

`stage3_q400_detached_projection.hpp` selects at the exact downstream
`Engine::lin(B.wo, att_, ao_, 128, nullptr, 0)` call. The native
`Qwen35::attn` staged route queues the original full-tile gate before
this call (upstream qwen35.cpp:1235–1264). `Engine::lin` accepts a
separate const input pointer and forwards it to `lin_raw`, preserving
all other arguments and output scaling (engine.cpp:4612). This is
source-shape compatibility, not verified native interception/linkage.
No whole-batch re-projection or extra WO call is permitted.

The contract clones stock **post-gate** bytes into 2 MiB disjoint
scratch, replaces only the already and correctly gated candidate row
at offset 65536 f32 (256 KiB), and changes only the input pointer.
The other 127 rows are byte-cloned from stock. A missing/invalid
candidate passes the original untouched input to WO exactly once,
before any shadow is built. Wrong/unverified observation is terminal
with no WO call; after WO begins, no fallback or retry is safe.
The targeted test verifies every sentinel, unchanged authoritative
stock and other call arguments, reentry, rejection and WO exception.
This trades a bounded 2 MiB scratch plus copy for no partial writes
to authoritative attention. It is not a speed claim; the host
`std::vector` is a test model, not proposed device allocation.

A future private native arm still needs to prove interception of the
exact dynamic WO edge (not any generic `lin` match), sequence/fence
for detached same-row native gating with correct `qg_` row and stride,
stable allocation through the last asynchronous WO read, and exactly
one original projection. This host gate consumes already-gated data
and does not claim that a candidate was generated/gated correctly.
Do not change support or wire the original observer/production route.

## Compile-only native exact WO bridge

`stage3_q400_native_projection.{hpp,cpp}` provides a separate
`--wrap=_ZN6strata4poly6Engine3linERKNS0_3DevEPKfPfiPKvi` bridge; it is
not linked by any existing target. The retained pinned Qwen35 object
has external relocations to that symbol and the native sigmoid
wrapper. The bridge reuses `pregate::native_call` and requires the
exact prompt owner, layer 3 block/WO, call dimensions, stock pointers,
position and stream. Other calls pass through; the matching WO edge
fails closed if duplicated, out of order or differently shaped.

The new private driver must call the scope's stock-gate method in
place of its usual forward, never both. It forwards stock unchanged
once. At WO the bridge clones only into its separate 2 MiB allocation,
copies the already-computed kept pre-gate row from scope-owned host
memory, and invokes native sigmoid **only on the scratch row**. For
this detached call native kernel indexing gives gate base
`qg_ + 2*65536 + 256`, width 256, 16 heads and stride 512. The
bridge calls real WO once with original weights and `ao_`, then
records an event on the original stream. Successful close waits for
this event before freeing scratch; error cleanup requires stream
retirement (otherwise terminate). Neither error path calls WO again.
A missing or nonfinite candidate instead selects stock before WO.
The slot is synchronous for this diagnostic bridge, not a speed claim.

Verified against the prior pinned compiler flags/headers and the
Qwen35 relocation table only. No device/API execution or new model
probe. Remaining gate: attach the **existing exact-capture** kept
producer to `stage_kept` while the selected native store/gate scope is
live, preserving its causal support and one-call ordering. This
requires an explicit private driver/separate arm, linked edge and
same-owner stream checks; this ABI object does not prove those, actual
asynchronous runtime correctness, or any replacement logit metric.

## Separate replacement V2 arm and prospective one-run control

`stage_q400_replacement_v2.py` produces a separate driver and sibling
headers/capture TU from exact source pins. It does not change the
read-only observer, stock V1, the policy or any build target. Only the
already-computed kept row from the exact validated `Sample::before_gate`
can reach `stage_kept`: the existing gate validates matching scoped
engine/block/stream, stored query, clipped Q8 planes and causal horizon 401
before this borrowed reference becomes visible. The native projection
copies the row into scope-owned storage before the callback returns.
The driver refuses a nonfinite row; this arm must actually select the
candidate, not silently pass fallback as evidence. It records one
accepted projection and the original f32 little-endian kept-row digest
only after the enclosing eval's ordinary fence/acceptance. Outputs
must have fresh distinct `replacement.logits.bin` /
`replacement.heads.json` names and detached-WO sidecar path label;
the existing observer admission and f32 byte-parity validator are not
a replacement-arm success predicate.

If separately approved, run **only** this arm with a new supervisor.
Use the same independently pinned model and prompt/forced tokens, one
current READY capture, read-only device guard, exact wait, and new image
and config pins. For the original 33 rows, pin the existing verified
observer baseline (32,778,240 bytes, SHA
`30d6bc73cd4ff7a91183926f24c364c828255f326b1584c6a71821ba358b7d4b`);
require 33 finite resulting rows at exact extent and report each
same-index f32 absolute max/RMS/changed count and exact hashes vs this
frozen baseline. Do not require byte parity, retune or re-execute the
native control. This is a scoped baseline comparison, not strict
same-run custody. Isolate the intermediate by requiring one accepted
q400 kept-row digest and one native WO receipt, preserving the same
support receipt and all 16 heads; separately report same-packed
kept-vs-full and original-vs-result logits. These arm checks do not
claim independent numerical identity on the gated scratch or other
127 post-WO rows at runtime; capturing them needs a separately
justified witness, not an additional model run by default.

## Actual scratch isolation witness required for the diagnostic arm

Static copy/index proofs are necessary but not enough to detect a
runtime misroute or stale stream/buffer. Before the only real WO call,
the diagnostic bridge enqueues stock and scratch D2H reads in order,
after the original gate (and detached row gate), on the owner stream.
Both host readback allocations live through the checked retirement
event recorded after WO; the native process then exclusively seals
`replacement.scratch.f32le` (two 2 MiB little-endian f32 tiles, stock
then scratch). This adds exactly 4 MiB of bounded readback, not a
second model/control run. The detached candidate arm remains private.

The supervisor requires that exact artifact and independently
byte-compares both intervals outside q400 row 16, validates both
4,096-float gated rows finite, and records each row's SHA and changed
count plus the whole witness SHA. This reports the actual gated
scratch row including if numerically unchanged; no new arbitrary
threshold or claim of bit equality to a CPU sigmoid is introduced.
The separate kept pre-gate producer digest is retained. Stock/scratch
bytes are independently compared from D2H material, but the route
still relies on the pinned instrumented child and same-stream ordering;
it is not an independent device trace or strict historical custody.

## Sealed single replacement diagnostic

The one guarded trial exited 0 and the 4 MiB witness verified all 127
other post-gate rows byte-equal; both 4,096-cell q400 positional rows
were finite, with every candidate cell changed versus stock. The one
WO claim and same-capture sidecar passed. All 33 finite output rows
differed in raw bytes from the qualified frozen comparator, yet all
33 top-1 IDs agreed (first ID on ties). With max-centered f64
log-sum-exp and compensated summation, baseline-to-replacement
softmax KL (nats) was mean 0.005744410522895279, max
0.029868590747420275 at row index 14; reverse KL mean
0.005662010788517066, max 0.02761173447361177 at the same row.
Row 0 is after the prompt; rows 1–32 are teacher-forced continuation
positions. One prompt and one fixed sparse edit do not establish
generalization or free-running continuation fidelity. No numerical
threshold or release decision was inferred from these numbers.

Cheapest next architecture discriminator, if separately scheduled:
a fixed synthetic staged prefill (same GQA geometry and predeclared
frozen support) comparing a genuinely device-resident kept reader
against exact-layout full reader, with an all-support invocation as
the routing/algebra control. Count admitted K/V rows and time the
reader together with membership preparation, stream synchronization
and publication for the full 128-row tile. A single sampled-row
CPU oracle routed after dense plus a 2 MiB clone is structurally
useful but cannot eliminate dense reader work; don't use its elapsed
time as a sparse speed estimate. Only if that micro demonstrates
a viable end-to-end mechanism should generalization move to a
predeclared small held-out prompt/query set, with frozen support
policy and distribution/quality criteria fixed before looking.
