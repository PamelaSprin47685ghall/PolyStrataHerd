# Moving the fixed q51 evidence to a candidate eligible for scale

The observed q51 candidate and complementary fallback prove one
layer-39 singleton under the fixed 20+32 profile, not a selectable
feature. Keep that frozen driver and its 33-row comparison intact.
The launch and storage arithmetic is in
[SAW-PREPARED-DISPATCH-BUDGET.md](SAW-PREPARED-DISPATCH-BUDGET.md).

## The first admission blocker is per-layer authority, not a large cap

The current capture's single ledger calls `validate` only after the
tenth attention layer. Layer 39 can therefore prepare its q51
self-read at its output projection. An earlier layer's original
projection must finish before subsequent attention layers can even
produce their new K/V. Simply generalizing `layer=39` would either
force every earlier layer onto the stock path or incorrectly assume
later layers' staged rows already exist; globally validating early
would grant incorrect native cache authority.

Add a private, per-layer self-read capability based on the **same**
outer eval reservation. Issuance requires the layer's exact two
physical packed receipts, completed on the owner stream, and the
same source span, old global committed frontier, owner, sequence/slot,
layout, generation and exact lease id. The layer may read only its own
prior committed prefix plus the newly completed causal portion through
its query. It cannot authorize a different layer, a foreign slot or
private future rows. Global native cache publication still requires
all ten ordered layer completions, the actual accepted extent and a
successful fence. A stale same-frontier lease must not inherit an
older layer's capability. A rejected/unknown operation poisons or
quarantines only the possibly in-flight backing; no next owner may
reuse it on the basis of an optimistic report. This does not require
changing the existing committed q51 receiver or benchmark harness.

The cheapest distinguishing micro for this change is one bounded
host case with fixed old prefix and one newly reserved row, two
physical head receipts and **two layers**: the first layer can see
its own appended row before the second pack, the second layer cannot,
and an attempted global commit is refused. In the same fixture
finish the second/full ordered receipt set and commit once; branch
before finishing to replace a same-frontier lease and show the old
layer capability is stale. If a distinct native proof is later
needed, use the next private short fixture at the first active layer
and expose a second layer only as an ownership/causality witness, not
reuse the fixed-layer outputs as proof.

## Parallel device and runtime prep

- First independent device code change: one grid of eight query
  blocks for each physical tile, preserving the same scratch event,
  per-query accumulation and status. This changes the diagnostic
  loop cost from 18T+17 to 4T+17, not its numerical formula. Use a
  single later distinct device micro with two physical heads, full
  Q16, an 8+4 tile boundary and one late corrupt row on an isolated
  stage. Compare all outputs, ensure the invalid row cannot publish,
  and record actual launches; no earlier q51 observer run. That
  proves group indexing/retirement, not that 4T+17 is fast enough.
  A bounded multi-tile resident device sweep is then needed to remove
  host launch growth without a context-sized scratch or handwritten
  producer/consumer races.
- Lift hardcoded endpoint 52, position 51, revision 33→34,
  lease 34, layer 39, seven stored descriptors and 20+32 fixture
  admission only in a new private implementation. Keep fixed
  architectural geometry D256, Q16/KV2, the ten native attention
  layers 3..39 step 4 and GQA mapping for this particular model.
  Compute query end from its live lease and immutable device profile;
  iterate descriptor tiles one at a time on the owning stream rather
  than retain an unbounded host tile array. Actual layer and exact
  pre-gate projection/weight/destination identity must still be
  revalidated for each dispatch. Preserve old original gate input
  and explicit terminal no-fallback after candidate selection.
- Separate **resident capacity** from **maximum producer append**:
  current `NativeSawCapture::limit` simultaneously caps the ledger,
  source/profile checks and fixed encode staging at 128. Allocate
  resident arenas by admitted context and per-slot budget; bound
  encoder stage by maximum supported append/chunk, not by context
  length. Do not allocate context-length FP32 source or device output
  evidence. Bind and fence actual physical allocation and workspace
  before generation change; account for stock and shadow in the
  private A/B until replacement/fallback storage is separately solved.
  Fit a short no-GPU address/capacity proof first, including exact
  128/129 old boundary and end-to-row overflow; use explicit byte
  budgets rather than a guessed context cap implied by VRAM.
- Formal dual requires actual two slot owners, their independent
  generation/lease and arena ranges, plus per-stream private gate,
  merge and projection staging/last-use fences. Current observer
  requires single sequence, batch=0, no alternate fallback
  routing/graphs/ring, and slot 0. Do not just delete those checks:
  either implement guarded exact dual call shape (including real
  batching, causal position and GQA), or hold dual authorization.
  First verify simultaneous disjoint lifetimes, including stale
  recycling, with a bounded two-slot case. No new full timing yet.

Only after those correctness and affordability gates, freeze the
feature profile, exact disabled/native comparator, diagnostics and
predeclared quality/performance limits. Then run formal 512-token
single/dual with all 511 intervals, and the long-context target at
its actual admitted geometry. A larger-cap diagnostic that keeps
both complete caches and uses the prior unfused per-tile launcher
is not an acceptable stand-in for a long-context feature.

### Scoped CPU capability implemented

`NativeSawCapture::LayerSelfRead` now grants the just-completed
ordered layer its exact causal geometry without changing global
`SequenceLedger::validate`, `publish`, or any old committed receiver.
The capability binds to the capture object, exact layout instance,
current layer, owning stream/model, sequence, old epoch and monotone
lease. It expires at the next layer, a begin/cancellation/acceptance
transition or poison. As before, callers bind actual device allocation
and prove the successful retired encode covers both intended physical
heads; a reused object address without a new incarnation is not a
new authority. The private visitor uses the existing canonical tile
walk, rechecking liveness after every callback, not a second
layout/tiling implementation. Callers must retire any work queued
before a rejected visit; partial descriptor progress never publishes.

The single O2+UBSan combination fixture shows layer 3 only can see its
own new rows before layer 7, both physical mappings and exact q2
clipping over a two-row reservation, no global prepare or publish
while only layer 3 is done, stale same-frontier retry, permission
handoff to the next encoded layer, and all-ten final native commit
unchanged. A cancellation in the first visitor callback stops tile
two even though the committed epoch is unchanged. No HIP, benchmark,
live adapter, model or old q51 artifact was run or changed.

### Compile-qualified staged all-layer cap512 path

The staged observer is a separate private `NativeSawStaged512` adapter,
not a change to the verified q51 mode or artifacts. Its tagged local
ledger admits up to 512 resident positions but at most 128 per producer
append; original capture construction and exact original cap128 entry
points remain cap128. Shared Qwen35 capture/pack/endpoint helpers have
separate fixed-cap512 entry points; the same ordered original store,
retired physical head packing, owner checks and all-ten publication
apply. A fixed 8,192-row layout allocation (the same <64 MiB backing
used by the existing private profile), 128-row encoder stage, one
bounded B=8 decode scratch, 16 summaries and one detached D4096 row
remain independent of resident horizon. The staged reader binds real
device ranges, exact owner stream, current layout instance, layer and
lease, and uses the previously qualified batched launcher/normalizer,
then drains before validating all sixteen terminal states and finite
detached values. A failed drain terminates rather than freeing
possibly in-flight backing.

The separate optional native projection wrapper probes each of the ten
actual singleton attention layers at its exact original `B.wo`,
`att_`, `ao_`, position/owner/site, then calls the real projection
unchanged. Prefill chunks may produce ordered packed receipts but are
stock-only (no private projection probe and no larger append). There
is no candidate pointer redirection; a staged singleton must observe
all ten local reads and the original completed accepted endpoint before
returning the detached one-layer record and per-layer batch counts.
No observation changes the native output. Staged scope supports only
the exact one-sequence, no-graph/no-ring/ordinary profile; dual and
actual feature replacement remain separate gates.

The cap boundary CPU fixture reaches 512 as four bounded 128-row
transactions, rejects a 129-row append and a 513rd resident row, and
verifies the original constructor still stops at 128. Native glue and
capture translation units were compiler-qualified against the pinned
ABI, and the detached reader was compiled for gfx1030. No image was
linked and no model/device launched. The next staged link gate is a
separate fixed registrar/driver and strict process receipt; any later
first real probe can answer the distinct >128, all-layer question at
the first singleton immediately following a proved 128-row
prefill, rather than rerun q51. Its stock control must match the
new exact tokens/profile; old cap128/20+32 logits cannot fill that
requirement. A cap512 is a structural milestone, not authorization
for 512 generated tokens **plus** prefill, dual, long context,
replacement or formal acceptance.

The new fixed private driver is linked and statically qualified.
`stage_saw_staged512_driver.py` checks the archived driver SHA and unique
staging anchors; it uses only exposed diagnostic token IDs. The new
LE32 fixture SHA-256
`cbc954dabd114289bf26ac58b0bfcc336319662032967de1bbd9888590a177d6`
has exactly prefill [0,128) without logits, followed by the first
singleton q128 to accepted endpoint 129 and exactly one original
248,320-float logit row (993,280 B). The 512 is resident capacity,
not token-generation count, and max producer append remains 128.
Observer mode requires the ten distinct ordered attention layers,
six physical batches per layer (129 rows with 64-row batch limit
across two groups), Q16/KV2, successful endpoint and a separate
little-endian pre-gate fingerprint per layer. Those fingerprints
are diagnostic, not independent numerical evidence.

The linked image SHA-256 is
`9009b99299cbaec2d6af2fea589ea773b52428a4e639e6639c57edd5dcb77ad4`.
Its actual native Qwen35 gate call leads to the private observer
wrapper and one unchanged real original `Engine::lin` with the
same input/output/weights. It retains the exact pinned upstream
operands and native entry windows, plus static ELF interpreter/
dependency shape; no q51 bridge is linked into the new driver.
Observer stalls can affect time, so this is not a timing arm.
`--native-out` is available as a separately scoped unarmed
same-image control only if future evidence requires it. This exact
new profile cannot borrow old cap128/20+32 logits. No ELF execution,
HIP initialization, model access or GPU admission was part of this
compile/link step.

### Observed cap512 stock-authoritative boundary

Exactly one guarded fresh observer ran at 2026-12-01 00:33:47.727310 UTC
on PCI 0000:07:00.0 with 102,031,360 B seen in use before launch.
The supervisor held the private GPU lock through direct child wait,
executed the pinned image through its admitted FD, and used only the
exact same model descriptor as the independently previously streamed
full SHA receipt. It did not reread weights for a new hash. Actual
child, independent release-order checker and wrapper all exited 0.
The 17-entry terminal manifest verified, SHA-256
`f32c3aec21bb1da5c8c00abd182385222af9946402653f0af0fe0a94321afe69`.

On the fixed [0,128) prefill then q128→129 fixture, the checker verified
ten unique in-order per-layer receipts (3..39 step 4), Q16/KV2, six
physical aggregates each, and recorded a distinct detached fingerprint
per layer. The layer status records only follow native accepted 129
and final fence/output closure. No candidate pointer was selected,
and the wrapper called the original projection with unchanged
arguments. One complete finite original 993,280-byte logit row was
sealed as
`c32aa91eb61fa54c2403a186c93c142b4d06324c3d7743785c04d66b494cea3c`.
No comparison or unarmed control ran, so this is live stock-output
observation beyond the old cap128 boundary, not stock byte parity,
candidate replacement, output quality, latency, dual or a generated
512-token benchmark. The next route with a substantially different
question must be independently justified; do not rerun this observer
simply to reconfirm its terminal facts.

### Fixed formal-shaped single capacity and per-layer selection custody (CPU)

For this exact 128-token prefill, reserve **640 resident rows**:
128+512. A particular sampler could emit the final token without a
subsequent model eval, but assuming the last token is never consumed
would leave a fragile acceptance boundary. The new private fixed
admission is one sequence, one designated slot, 128 prompt rows,
512 output budget and 640 resident rows, not an arbitrary option or
change to production capacity. A different frozen prompt needs a
separately checked prompt+512 sum. The same bounded 128-row encoder
and fixed existing arena/scratch discipline applies. The old 128
and staged512 constructors remain independent modes.

`NativeSawAllLayerSelection` now models a future exact live pointer
selection for all ten ordered singleton attention layers. Its
`prepare_exact_layer_self_read` issuer commands require the actual current
singleton reservation and monotone lease id for each layer, not a
consumer-reconstructed mask. Each stage carries the exact native
block/weight, owner/sequence, stock/candidate/output disjoint spans
and this layer's complete gated candidate. Only a recognized retired
rejection may choose the original stock input **before** that
layer's one projection. The next layer cannot reuse staging until
this exact native projection's distinct last-use proof retires.
The original native residual and subsequent layers may already
depend on earlier selected candidates: choosing stock for a later
layer is a recorded hybrid, not a rollback of the token or an
all-stock/all-candidate measurement. Unknown or post-dispatch failure
is terminal and cannot retry. An exact accepted outer foreground
fence and actual all-ten native ledger publish are still required
after all ten layer dispatch receipts.

The pinned native `Engine::lin` uses `lin_raw` and optional `axpy`;
the n=1 float/quantized paths consume inputs on the owning `st_`.
A future adapter must link-check the actual exact `B.wo` call and
record a per-layer last-use retirement on that actual stream before
shared gated staging is overwritten. Gate retirement alone is not
this last-use evidence. Do not assume this claim applies to a
different multi-stream or batch path. The independent CPU fixture
covers exact 640 admission/end, all-candidate/all-stock/hybrid
outcomes, pending prior layer rejection and the no-fallback terminal
on either unknown prework or post-projection closure. It uses
synthetic terminal reports, performs no native projection and does
not lift the current live cap or rerun the cap512 observer.

**Dual explicitly withheld:** staged eligibility requires
`q.sequences()==1`, slot 0, `!opt.batch`, and no `rows_of_`. Actual
batched Qwen35 uses `attn_rows` rather than the ordinary singleton
path when `rows_of_` is present. Success in two separate single
processes is not this dual mode. Admit actual slot-specific position,
reservation/revision/epoch, backing+stage and stream retirement in
the native batched dispatch, with both slots independent even if
they share a computation stream. A stale/recycled slot must not
inherit the other slot's projection ticket. Only then can a single
same-image paired cap640 512-token shape form the single part of
formal evaluation; dual requires separate proof and external
predeclared criteria. Never substitute the prior stock-only probe.

### Quarantined cap640 q128 projection connection (compile/link only)

`stage_saw_formal640_q128.py` accepts three exact staged512 source hashes
and generates a distinct image from the frozen [0,128)+q128 fixture. The
archive and its native reader are unchanged. Cap640 is an allocation limit,
not coverage: this image refuses any other eval span. At the exact original
native attention projection, a separate buffer receives the detached row and
the same native sigmoid gate. Stream retirement and finite gate rows precede
selection; after calling the original `Engine::lin` once there is a distinct
stream retirement before the slot may be reused. Stock skips retain the
current trajectory; terminal and mixed routes are not a qualified candidate.
Both arms use the same cap640 image; the native arm has no shadow install.

Image `saw-formal640-link.h1KJxe/candidate-q128` SHA-256
`343b1b431c51b61443d2a7fe8879e2fa227b00b96e3a3b60501662f28370215a`,
17-input manifest SHA-256
`70344262b6972ecf9677fe2f11e4e95d22fc561a65a6d39114e6795ae0afdae5`.
Linked q35 native at 0x1214fb6 calls its original gate, then 0x1214fde
calls the wrapped projection; unrelated linked projection sites retain
the original route. Sidecar `SAW640G1` is exclusive after logit close,
491592 bytes (8-byte magic, 8 LE uint64s, then ten pre/gate/gated f32
triples). Independent checker validates ordered accepted records, route
mask, all retirement markers, finite logits, and elementwise gate against
FP64; one valid CPU fixture and three negatives passed. This sidecar does
not independently recompute the packed attention or the final logits.

The existing cap512 stock-authoritative output is diagnostic only. Native
Qwen35 sizes score scratch/chunks from effective context (`qwen35.cpp`:
252–285, 400, 1034), so the analytical fact that both contexts fit q128
is insufficient to treat them as one exact comparator. An exact paired
claim needs the same-image cap640 `--native-out` control. No model/device
run, formal generation, dual-slot, or deploy readiness implied.

The separate V2 lineage image supersedes V1 for the prospective one-arm
q128 experiment without changing either earlier image. It records each
layer's Q16 plus both physical groups' producer-addressed packed 129-row
planes, not the consumer's tile descriptors. This adds one Q read and eight
2D plane reads per layer under the existing preselection drain, no new
kernel or synchronization. The exclusive `.lineage` sidecar is exactly
1,708,072 bytes: `SAW640L2`, eight LE u64s, then per layer four f32 rows
(pre, gate, gated, Q) followed by packed planes for KV0 and KV1. Plane byte
widths are (128,8,256,16), with 129 rows for each plane. A grouped
independent FP64 contraction decodes each physical group once, then checks
all sixteen query heads. A CPU fixture with distinct layer/KV outputs
passed; a corruption in the last V scale of layer39/KV1 failed the packed
check although the gate evidence stayed consistent. This tests same-packed
lineage, not an independent repack of f32 K/V producers.

V2 image `saw-formal640-lineage-link.QpQxUC/candidate-q128-lineage`
SHA-256 `23dc7c71e13cfcdf990691de144d503ec17f9853be00ce5bd62af316c516b3cc`;
manifest `e0b6517ccf14192f2e2c2f42c50dfc41bfc2536a28fb5dddfaa7ec846fcb2751`;
offline checker `e3de5eba14e579b7328270d463d9b9e3b040814e4cdf585d250ed0793be19a3d`.
Linked original attention native gate at 0x12153f6 and wrapped projection
at 0x121541e. No GPU, model, or cap640 control was run.

The original V2 CPU namespace was refused before device work: its actual
CLI still used `--out` and the CPU marker still said 512. A new
`stage_saw_formal640_q128_launch.py` changes only the main object and binds
both the CPU marker and native options to the same compile-time 640
constant. Exact final image `saw-formal640-q128-final.mKjRs5/candidate-q128-lineage`
SHA-256 `584a9a99ef78ad752f8209984500cad30569fabeea0edc4ecd944c00149521d1`
and manifest `83a8117c7ca24a2fd625b31cf304c8092bca2f49569d83456ac0d8a69479d38a`.
CPU execution of the actual image descriptor checked help, exact
`--candidate-out` preflight at 640, and exclusive refusal of stale
`--out` with no output. The first launch supervisor also refused before
locking because it used the wrong cwd for a repo-relative manifest. The
corrected supervisor uses the actual repo cwd, the pinned historical
streamed-SHA recipe and success receipt, and all three archived stat
records against the live no-follow descriptor; it passed up to, but not
including, opening the GPU lock in CPU-only mode.

The one genuine candidate ran only after device-node availability was
verified in the tool-reviewed scoped namespace. The default namespace
refusal is preserved and launched no candidate. Actual terminal artifact
`saw-formal640-scoped-actual.UcWGPP`, checked manifest SHA-256
`8cecd2fede16df5992a1e04f09fef94c899e2333b87162f1c77f8afee42d57b8`.
The exact pinned corrected image exited zero after one native prefill and
one private q128 evaluation; accepted mask 1023, all ten actual projection
retirements, one finite logit row. The independently producer-addressed
same-packed check passed for all 160 queries over 129 rows: maximum
packed-contraction absolute error 4.73876025e-7, maximum native-gate
absolute error 2.16999623e-7. The clean guarded run did not rehash model
weights or collect a cap640 stock comparator. It is a bounded horizon
and projected-route result, not source repack, stock parity, performance,
full generation, or dual-slot evidence.
