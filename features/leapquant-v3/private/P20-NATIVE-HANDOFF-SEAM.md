# Private p19→p20 continuation seam: ownership before routing

This is source review of the pinned upstream and the existing private replay,
not a new runtime image, validation result, or change to production.

## Exact hook and why a pointer swap is unsafe

Use the **ordinary `Qwen35::gdn(Block&, int)` trampoline at layer 0,
native position 19, one row**, wrapped by a separately qualified private
driver that observes the exact outer eval 19→20. The existing GDN pair
tracepoint already identifies the owner, layer/block and actual post-eval
position. Within this call the stock
`strata::poly::conv4_silu` hook (already used by
`qwen35_projection_tracepoint.cpp`) is the narrow producer boundary:
both `lin_pair` calls are complete in stream order, projections and
gate operands are live, and no recurrent state has yet been updated by
this native layer. At hook entry verify projected input/output pointers,
width, stream, one row, exact native `B.past`, no snapshot/record flags,
and the established single-sequence uncaptured profile. The current
projection receipt is hardwired to cold pos 0/57 rows; it cannot be
relabelled as evidence for pos 19/one row. Capture only the necessary
live row (same stream, before native scratch reuse), with post-layer
`gated_` private readback if the output boundary is being checked.

Do **not** assign new addresses to `Block::past` or `Block::s`, even
temporarily to get a passing ordinary row. In pinned `qwen35.cpp` the
pair is allocated as contiguous offsets within `state_` (`alloc_caches`),
and `save_layer` calculates `B.past-state_` then copies both planes as
one span. Batch/snapshot code computes offsets for both pointers;
`Engine::seq_state` rebases from those offsets, and global restore/copy
routes operate directly on `state_`. Besides omitting the draft during
bulk operations, subtracting an unrelated candidate pointer from
`state_` is not valid C++ pointer arithmetic. A temporary or direct
swap also does not redirect the engine-owned projection, state, gated
readout, or output scratch safely. Bypassing those readers in the
current fixture does not prove they can be bypassed in production.

An actual handoff therefore needs a **separate private owning pair handle**
and adopter/dispatch abstraction, not a third use of the detached
adapter unchanged. Pin original and candidate allocations, exact owner
and generation, position and layer, and one distinct completion/last-use
receipt per stage. Resolve the immutable pair for the private dispatch,
keep old-reader references until their events retire, and publish one
new handle (both planes, state/output policy, and endpoint together)
only under the same serialization after the accepted outer endpoint.
Never publish at the inner GDN return, since subsequent layers or the
outer commit can still fail. Unsupported graph/speculative/save/load and
multi-sequence routes must refuse the private candidate. A later real
integration would have to define how every eligible reader resolves the
handle or preserve coherent canonical `state_` contents. Existing
private receipts provide neither an adopter nor that invariance.

The first host-only step is now `p19_owning_dispatch.hpp`. It keeps
state and first output in immutable pair backing, binds the existing
exact import/first-row audit to a distinct terminal-pair readback and
the actual accepted 19→20 identity supplied by the caller, then
publishes with one atomic shared-handle compare/exchange. Only the
ordinary reader with a complete matching key resolves a handle;
unsupported readers may not borrow these private planes. An existing
old reader retains its ownership through publication, while the old
generation no longer resolves for new readers. The CPU fixture
exercises competing publications (one winner), foreign/unsupported
access, stale or rejected receipts, and exact terminal byte provenance
without rerunning p19 arithmetic. This is a model of host ownership,
not a device allocation lifetime implementation. A future GPU adapter
must hold each resolved loan through its observed last use; shared
pointers alone do not record HIP completion.

The compiler-checked non-mutating interface
`qwen35_p19_observation.hpp/.cpp` supplies the next independent piece:
it borrows the live layer-0 convolution operands on the owning stream,
queues separate source (p19 pair and projected operands) and terminal
(p20 pair and gated output) D2H observations, and completes two different
event recordings. Both must retire, plus the originating stream and
outer native p20 endpoint, before a caller can get a read-only owning
snapshot. No device pointer escapes; its event fields are historical
same-process identifiers, not usable event handles. All writes are to
private recording storage. Unknown DMA completion prevents unwinding the
borrow. This interface is not registered or linked by any binary and does
not authorize a new engine trajectory. A future caller must independently
pin that trajectory and install the two exclusive originals.

## Smallest controlled integration experiment

1. Keep the original native path authoritative for this first hook trial.
   Qualify the approved single row and independent original control.
   Reuse the pinned exact p19 state and row-19 record only after confirming
   exact current layer/source/profile equivalence. Cross-image equality
   is not same-image capture. If the current live p19 pair or projection
   differs, report scope mismatch rather than importing old sample bytes
   into a different native trajectory to force a pass.
2. From one qualified GDN producer observation, perform the exact candidate
   recurrence into a private handle using live row operands and separate
   writable state/scratch/output. Run the stock original **once**; compare
   complete pre-W_o row and causal `B.past`, with tagged exact lagging
   and post-eval accepted endpoints. A hypothetical candidate must be
   inaccessible to a new reader before publish. Test a stale-generation
   (or known failed preparation) branch with the same pinned inputs;
   no GPU recurrence is needed for a fault the receipt gate rejects
   before enqueue. Also hold a bounded old-reader borrow across private
   publish and require its immutable backing remains valid, while a
   new resolver gets only the accepted candidate. Assert original path
   row/logits unchanged. This exercises the private handoff at a real
   seam; it is not a claim that native engine readers were switched.
3. If anything fails before original resources are written, reject the
   draft and use the original, at most once. If stream retirement is
   uncertain, abort the private process without freeing/reusing borrowed
   backing rather than assuming fallback can repeat the row. Do not
   replace an already advanced original by replaying it, nor copy the
   staged result back in place as a surrogate for atomic publication.
   The next active-route trial requires a private owning dispatch that
   deliberately routes input, recurrent pair and output together and
   can prove every relevant reader and fallback follows it.

The completed one-row detached trial already answers exact detached
import, completion and stock-kernel first-row arithmetic. The old
rank-2 detached archive already measures codec residuals; no separate
repeat is needed to pick parameters. If/when an exact private seam
handoff is shown, compare one fixed previously decoded `B.s` branch
under that same qualified adapter, while keeping `B.past` exact and
never treating its approximation as tolerance for ownership defects.

## Remaining mechanical bridge (not qualified)

Do not pass the observer's historical event values to
`p19_owning_dispatch.hpp` as though they were the candidate's events.
The observer loans a **native** p19/p20 host snapshot, sealed only
after its own accepted eval and source/terminal recordings; the
dispatch's regions denote newly copied, immutable **host** allocations.
Neither describes the candidate GPU allocation or its import/last-use
events. The detached executable allocates a fresh unrelated stream
and uses frozen-file inputs. It cannot be reused unchanged as a
same-stream continuation receipt, nor can a process token or address
comparison prove that it consumed the observer's bytes.

The only remaining experiment that changes the structural decision is
one source-loan-to-owned-candidate path in a single private process:

1. Pin the admitted native engine owner, sequence/experiment, p19→p20
   accepted token and exclusive hook image. Keep the exact immutable
   native observation loan (both endpoints, eight operand slices and
   row output) through its candidate use. This p20 native sample provides
   a possible independent matrix reference, which the existing detached
   archive does not have at p20.
2. Invoke a narrow stock recurrence adapter on that same qualified
   stream, not the old executable's private new stream. Allocate
   exclusively owned device pair and scratch/output, copy only the
   observed p19 pair and one-row operands, check both imported planes
   under a fresh import event, and launch one candidate row. At a
   separate fresh candidate terminal event, obtain exact p20 pair and
   output readbacks. Compare to the original native loan **while they
   are independently owned**. Hold every host/device buffer until
   verified terminal completion; failed retirement abandons the
   isolated process. No native recurrent or projection buffer is used
   as a candidate destination.
3. Only then create and publish the host owning snapshot. Bind the
   host draft to a verified physical candidate receipt by a typed
   transfer: the host regions are checked as copied-by-value payload,
   not mislabeled as the original GPU pointers. Keep the native
   accepted endpoint as its own authority and require the candidate's
   separately proven import/terminal lineage, plus exact payload match
   to the host draft. The stale-generation and held-old-reader checks
   can then use this same actual run with no additional recurrence.

The step 2 adapter is now compiler-qualified as
`p19_stock_candidate.hpp/.cpp`. It admits only the observer's own
one-shot sealed loan (exact owner, stream, token and generation) and
requires the original trampoline to stay alive. Twelve exclusive
candidate GPU regions cover state, eight operands and writable
scratch/output. It borrows no native device pointer. Its two newly
created events are distinct from each other and the still-live native
observer events. It checks exact p19 import, submits the original
ordinary convolution and stock GDN for one row, and requires the
independently observed native p20 pair and row to be byte-identical.
The future runtime caller must pin the linkage, remain serialized
through the operation and keep the registered originals live.
The compiler check did not create or run a binary, allocate GPU
storage or execute any native route.

Step 3 is represented by the compiler-checked
`p19_stock_transfer.hpp/.cpp`. Its friend-only dispatch entry consumes
a genuine sealed candidate receipt, checks the independently supplied
experiment/run/native owner/token against both original and candidate
scope, and checks exact p19 original/import and p20 terminal payloads.
The physical allocation ranges and event identities are validated as
historical GPU facts only. The dispatch constructs its own immutable
CPU-backed pair and row from terminal bytes, then chooses one accepted
logical handle with the atomic compare/exchange; it never attaches the
GPU receipts to CPU span addresses. The old CPU loan remains live for
held readers. The host abstraction does not itself execute any HIP code.

`p19_native_trial.hpp/.cpp` now supplies the narrow compiler-checked
registrar and trial composition. It verifies the x86-64 member-pointer
encoding, 16 untouched patch bytes, nonaliased hook addresses and GNU
wrapped convolution symbol before installing its GDN trampoline. The
convolution wrapper leaves stock prefill outside the trial alone.
Within one admitted p19 evaluation it requires the independently
frozen static weight slices and an independently sealed same-run
original before opening the private candidate path. A refused token leaf and
the accepted host publication share that one recurrence. The new
reader and held old reader are checked; snapshot lookup is refused.

Binary qualification and activation remain separate gates.
`p19_native_trial_main.cpp` links the dedicated driver against the
independently pinned unchanged stock Qwen, convolution/GDN kernels
and Dobby inputs. The verified linked image has 16 leading GDN NOPs
and all three GDN convolution callsites resolve to the private wrapper.
Image SHA-256: `a880dfc859e7fb8045f7906a7a18c95543db5f1a74552351b677ccfe2e7664ec`.
It exposes no general replay route and has not been executed.

### Which frozen operands may actually be reused

The retained projection capture's **engine** call was a cold
`eval57` of all 57 tokens. The retained p19 state/readout was produced
by replaying [0,19) and [19,57) through stock recurrence on those
already-frozen operands, not by two native engine calls. Its exact
one-row detached check establishes same operands and kernel give the
same selected observable; it is not an engine projection invariant.

Pinned upstream `runtime.hpp` sets `kStageRows=32`. In `Engine::run`,
57 takes prompt scratch and the prompt data path, while both 19 and 1
use the short rows path. In `Engine::lin_pair` the short F32/BF16 pair
can take `gemv_pair`; separately called `lin_raw` can choose a batched
BLAS product for F32/BF16 or the guarded MMQ route for eligible quantized
weights across that threshold. The alternatives need not have the
same summation/rounding order, even in layer 0 with the same embeddings
and no attention at this layer. Additionally `conv4_silu` chooses
its parallel-row/state kernels from 16 rows and the sequential
kernel at one row. Its source preserves the sum order, and the
detached check already observed equality under shared operand bytes;
neither fact controls input differences from the engine projections.
Therefore it is legitimate to check exact equality if these partition
paths happen to agree, but not to assume, mandate, or manufacture old
p19 dynamic projection/state/output bytes for the new trajectory.

Use the private `projected_input_replay_main.cpp` as the stock
model/stable-input/link/wrap template (not its `eval57` call).
Reuse its independently pinned exposed 57-token prefix
(`33e534cc01118457ee0a4fa646e3fffc7514b9ce7b0c3a8746adcde1c6d2581a`):
retained byte/LE32 digest admission can accept the full small file
and use only IDs [0,20). The derived 20-token CSV pin is
`6f0abda98a0454dfccd63a7365f03fecda69045940d4ad6b6ba0b5e513cdccfe`
and LE32 pin is
`21709e121ea2386a3ab30cd5500eba01da237f7ccf9f74ac632207a17ddb7667`;
the 19-row prefix's final ID is 5255, next singleton is 13. Keep
the verified engine/link profile and 9,500 expert placement and
independently admitted single-file model; then native `eval` exactly
19 rows without logits, and once at p19 for only the singleton.

The missing dynamic external reference is with that exact partition:
native p19 `B.past`/`B.s`, native row-19 `proj/z/alpha/beta`,
and native p20 `B.past`/`B.s` plus whole pre-W_o output. Static
`conv,dt,a,norm` are model weights and can be compared to the
prior frozen source when the actual model/descriptor is identical.
The shortest structural control is the native original already
called once during the private [19,20) observation, independently
sealed before the candidate consumes any bytes. Compare that sealed
native control with candidate-owned state and output. The optional
cross-partition comparison against historical dynamic bytes is
diagnostic, not an admission equality. `P19NativeTrial::StaticWeights`
takes only the four cross-partition static weights; all dynamic
comparisons are same-run and exact. For a separate claim of unchanged whole-engine
output across images (which the current no-logits trial cannot make),
admit a matched unhooked [0,19)+[19,20) control or equivalent
existing artifact only if it has the same schedule and output.

For prelaunch proof, `p19_same_run_admission.py` has no HIP launch API.
It independently binds the exact linked image FD, the live regular
single-file model FD to the previously streamed digest/stamp (no model
body read), and exact prefix and static inputs to anchored parent FDs.
Its separately compiled CPU-only `p19_native_token_preflight.cpp` passed
using that same anchored basename and native token parser; no direct
last-component FD symlink is passed as a token path. The same runner
context must retain its descriptor/watch bindings across the actual
child and real wait. A future guard must separately admit the GPU.

The offline verifier requires actual exit zero, exact terminal marker,
independent 9,500-expert placement FNV, and a separately pinned
8,995,840-byte complete finite artifact. It independently checks native
static weights, exact candidate import/native p19 and terminal/native
p20 pair and row agreement, and p20 `B.past` shifting and appending the
actual projected row. None of these gates imply codec validation
through this adapter or replacement of the canonical engine state.

## Actual same-run result

The one guarded image ran at 2026-12-01 00:12:09 UTC on
PCI 0000:07:00.0 (102,027,264 B in use before launch). The external
wait recorded exit 0; the exact terminal marker and observed
9,500-expert FNV `ae5cad4c13c114c5` passed. The offline verifier
verified 8,995,840 bytes (SHA-256
`adbf882549221eeeb2d3c51658a6306b4a29b31cc9088e6200838f64abf36f92`):
exact original/import p19 pair; exact native/candidate p20 pair and
all 4,096 pre-W_o first-row cells; and causal p20 `B.past`. Row SHA-256:
`51c861a64c97d314f905953b432a0dbf9eacf35955ead432d2b7ddd516d47872`.
The runtime candidate also rejected the wrong-token leaf and retained
the old read-only host loan across ordinary private publication. The
canonical native engine remained authoritative; no logits, serving
switch, codec, performance or formal quality acceptance was measured.

An offline comparison to the old, separate 57-row projection archive
confirmed that exact dynamic equality was the wrong cross-partition
gate: 509,874 of 524,288 p19 matrix cells changed (max 0.00280094),
8,076 of 8,192 row projection cells changed (max 0.00163651), and all
4,096 pre-W_o row cells changed (max 0.000149965). This is a comparison
of different native schedules, not candidate error. No additional
model or GPU trial was needed for that diagnostic.

## Fixed same-partition codec input and CPU prediction

`p19_same_run_codec_cpu.py` reused the exact pinned CPU codec image
with rank 2 and row smoothing unchanged on **this** observed p19
`B.s`. The independent native raw receipt stayed immutable. Exact
`B.past` is unchanged; the decoded matrix SHA-256 is
`0e04668c3d0463671de85c8ca13a2ce24e010ca5cb5fd9d8da80222090b27908`.
The initial matrix max/RMS residual is 2.69805e-4 / 1.62470e-5.

Using the actual saved projected operands, the double-precision
CPU formula reproduced the exact-arm native first row to max
2.33881e-8 (RMS 5.82455e-10). Without changing anything except
`B.s` it predicts a max/RMS first-row difference of
1.89799e-4 / 1.12608e-5. The predicted p20 matrix maximum delta is
2.69645e-4. For each value column, the same-input affine perturbation
`E' = decay*(E - share*k*(k·E))` agrees with the paired computed
state difference to max 3.24e-15. This measures predictive formula
consistency, not native codec arithmetic or a quality threshold.

The immutable native receipt already gives the right first-row
control. If actual codec-device confirmation changes a later
decision, import this decoded `B.s` with the exact p19 `B.past`
and the retained one-row operands into a separate private diagnostic
adapter. Do not load the model solely for those values or rerun the
older detached archive. The exact-copy owning handoff remains exact;
a codec diagnostic must keep its approximation and adoption policy
separate and does not qualify service or production routing.
