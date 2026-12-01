# Minimal native comparison for the private D256 bank

No new GPU or model run is required for this design. The existing V2
archive measured CPU full-head contrasts at q7 from the accepted [0,57)
lease; it neither captured the original pre-gate vector nor exercised a
published bank. The current host bank dispatch intentionally admits the
last query of the exact committed epoch only. Therefore it cannot use q7
under that lease. Reuse the already approved 57-token first lease and
observe q56 for this different private claim. Do not shorten the prompt to
eight or replay q7 merely to make that archive appear suitable.

## Exact old-output seam

On the pinned ordinary Qwen35 path, `Qwen35::attn` issues the post-RoPE query,
calls its original store, computes attention, calls `strata::poly::mul_sigmoid`,
then projects by `lin(B.wo)`. At `n=57 ≥ kStageRows=32`, the guarded Hachi
profile has `fattn_==false`, so this is the original Q8 `attend_batch`
branch, not singleton `attend`. Capturing `att_` after the whole attention
returns is too late: the original gate overwrote it. Recomputing a standalone
singleton would not be evidence of the actual branch.

Build a separate private image using the archived native object and link
inputs and `--wrap=_ZN6strata4poly11mul_sigmoidEPfPKfiiibPv`, leaving the
existing two Dobby targets unchanged. Apply the wrapper only inside the
currently active original attention, after its exactly-once original store,
at layer 39, native pos 0 and rows 57, and match the exact arguments
`acc==q.att_`, `gate==q.qg_+256`, `n==256`, `rows==57*16`, `g_stride==512`,
`one_gate==false`, and the owning stream/device. Require one qualifying
invocation. Outside the private predicate forward original arguments
unchanged. For that invocation, before forwarding, enqueue just the q56,
Q9 vector from `acc + (56*16+9)*256` into fresh owned host storage on the
same stream; that queue order is before the original in-place gate. A
copy+record+retirement failure must fail the diagnostic, not pass by
finding an old nonzero host buffer. Original gating runs exactly once.
The pinned qwen35 object imports the real function as an external symbol;
before launch, verify the rebuilt `Qwen35::attn` disassembly reaches the
wrapper and the wrapper still reaches the real symbol, and reject any
unexpected extension to the observer's actual admission path.

The opt-in wrapper is implemented in `qwen35_capture_observer.cpp/.hpp`
under `HERD_HACHI_PRIVATE_Q56_PRE_GATE` and requires
`HERD_HACHI_PRIVATE_FIRST_LEASE_DIAG`. It only arms an explicit 57-row
first-lease witness at anchor 39. It retains one pinned host span disjoint
from ordinary K/V/Q staging, asserts actual current device and allocation
extent for the selected Q9 source, requires exactly one qualifying call,
and validates the copied vector after the accepted path drains. Both the
new and old observer objects were compiler-checked with warnings as errors;
only the new object contains the exact linker wrap and real references.
The matching private driver accepts an externally qualified
`--q56-model-sha` before the fixed replay arguments. It copies
`q56_pre_gate()` while that exact first-lease ticket is still live, and
would emit one detached 256-entry LE F32 original vector and two detached
256-entry LE F64 retained vectors (hex plus independent hashes) only after
the unchanged native logit file closes successfully. It computes the two
contrasts from those exact serialized values. The diagnostic does
not recompute q7. Using a model SHA argument does not attest the opened
model itself; a future supervisor must independently qualify it.
Compile every observer/main TU with the same opt-in macros (class layout
differs), and link the stated wrap in the fresh image only. Existing
observer/default images do not install it. The driver now consumes the
private bank and its native-vector control in the same observation;
the earlier standalone native-vector image need not run.

## Candidate publication, read and retirement

- The new opt-in private observer keeps the callback read-only and runs
  it on the live exact first ticket. Only after it succeeds may the
  observer itself publish fixed rank-1 K/V for layer39/KV1 with the exact
  frontier. A returned private bank route proves the bridge consumed
  that ticket. The same producer slot must then detach: accept its stale
  bridge revoke only in this exact verified-consumption branch; accept
  OK only when not published. Retire the completed producer slot before
  the driver can acquire the private bank. The producer slot is separate
  from the CPU bank ownership and the later private comparison does not
  asynchronously borrow the producer event. Callback or factor errors
  close this observation, not stock state substitution.
- Select exactly one physical head layer 39/KV1 and Q9, bind observed
  rotary policy, snapshot and committed Q56, and fix the retained IDs
  before launch (the most recent eight, [49,57)). Dispatch
  uses a held immutable host bank read lease for this exact accepted query.
  Never write the original `att_`, `q_`, native KV or logits. A later device
  comparison consumes only private backing. Keep three contrasts separate:
  original full native Q8, Q56 over the same retained IDs with exact
  captured K/V, and Q56 on those IDs with factorized K/V. Full-versus-
  retained mixes pruning plus native packing unless same-packed controls
  are additionally collected; factorized-versus-retained isolates the
  approximation at equal support. Pin original logits using the archived
  V2 control only after matching native route, bytes and runtime; do not
  label that cross-image evidence a same-image control.
- Reuse the verified SAW lifetime *protocol*, not its private header or
  executable. Keep detached candidate/output allocation identity separate
  from the capture event and original buffers. New publication requires a
  fresh writer recording tied to device/stream, owner incarnation,
  layout/revision, candidate slot and monotone serial. Every asynchronous
  consumer acquires the immutable bank and its backing before submission,
  records a distinct last-use event on the actual consumer stream, and
  retains ownership until that exact recording drains. A replaced snapshot
  forbids new readers but cannot reclaim old backing while the admitted
  consumer exists; unproved completion quarantines, not frees. No second
  recording into an outstanding event. If the first real diagnostic stays
  serialized on one stream, drain that one private branch synchronously and
  make no cross-stream performance or reclamation claim. Do not rerun SAW.

Start with a compile/link/import/disassembly check only. Launch one guarded
new image only after independently trusting opened model, input, runtime,
artifact receipt and guard policy. The integrated image is a stock-output
shadow; it does not authorize native replacement or performance acceptance.

## Reuse and admission checklist

- The prior V2 58+32 original-output control is eligible for byte parity
  across images, not evidence of any published bank or original pre-gate
  q56 contents. Require the existing 33-row/32,778,240-byte original
  logits SHA-256
  `a7e972e88dd744e8a615ca8324415730f821423b9d859378e426580322e0fd7c`,
  exact 9200-expert placement FNV `73f0fcdbcfa784f5`, and exact 34 accepted
  capture lines from the independently pinned archived stderr. Preserve
  the pinned native object and HIP/Dobby runtime; use the established clean
  environment and same fixture raw and LE32 token identity. The fixed
  private input parser binds exact raw bytes before handing retained token
  vectors to the engine.
- Reuse the pre-existing independently streamed GGUF SHA only when the
  fresh identity equals the model descriptor in both the verified SAW
  stream-hash receipt and Hachi V2 archive. A future supervised launch
  must keep the verified model argument anchored to the opened parent
  and check same-file/namespace stability across the actual child, and
  prove the approved single GGUF scope (or bind each shard). Before/after
  stat equality alone is not arbitrary pathname or actual opened-file
  attestation. Do not hash 14 GB again to recreate identical evidence.
  On Linux the reviewed private route can pass the actual opened regular
  file as an inherited descriptor and use `/proc/self/fd/N` as the model
  argument; the pinned `GgufFile` opens that path directly. Pinned
  `Shards` cannot silently open extra shards from such an argument:
  a split model requires a numbered first-shard basename and fails
  before loading any later shard. The exact descriptor already succeeded
  under an ordinary nonsplit basename in the archived run.
- Token files are different: the production replay parser opens them
  with `O_NOFOLLOW` and intentionally rejects a direct
  `/proc/self/fd/N` final-component magic link. The first guarded Hachi
  launch was refused at this token preflight (actual exit 1, no model
  opened and no logits artifact). For future use pass a held, trusted
  fixture **directory** descriptor and the fixed regular basenames
  `/proc/self/fd/D/prompt.csv` and `/proc/self/fd/D/forced.csv`. Pin the
  exact files at that directory, require distinct inodes, and confirm
  membership and identity before and after the child. Do not weaken the
  token parser. A small CPU-only binary compiled against its exact
  production header exercises both the admitted directory-relative
  operand and refusal of the original final-component FD alias and
  checks both raw SHA and canonical LE32 token identity.
- Under the same nonblocking cooperative single-GPU lock, verify one
  visible HIP device at PCI 0000:07:00.0 and fresh idle VRAM < 536,870,912 B.
  On busy, wrong identity or absent pin, skip, not retry/poll. Pin the
  freshly linked image, actual staged fixture and checker code. Capture
  one direct-child actual exit plus complete stdout/stderr/logits to a
  fresh private directory; independently seal those files on success.
  No second telemetry-only, q7, or native control invocation is needed
  if the stated control matches.
- `check_q56_bank.py` consumes the single record above, three exact
  vector planes (5,120 B before hex), actual success receipt, complete
  original logits and pinned archive capture log. It independently
  recomputes the max/L2 contrasts from serialized finite values, not the
  attention or tensor provenance. The first contrast combines pruning
  and native packing; the second isolates the factor changes at the same
  support, without asserting same-packed parity or a quality pass.

## Observed q56 result and remaining chronology gate

The one corrected guarded observer completed at PCI 0000:07:00.0,
with actual child/check/supervisor exits 0 and a sealed output manifest.
The 33 original logits rows matched the earlier independently verified
cross-image bytes exactly. The observed layer 39, Q9/KV1 bank retained
[49,57), fixed rank 1 for both K/V. The three vector hashes and all
contrasts were independently recomputed from the 5,120 archived bytes.

Let `a = exact_retained - full_native`, `b = factored_retained -
exact_retained`. On this one head/query:

| Contrast | max abs | L2 |
|---|---:|---:|
| `a`, full Q8 to exact retained (pruning and packing mixed) | 2.7030687450 | 7.5244999709 |
| `b`, same retained rows after factorization | 2.1045414381 | 5.9054478744 |
| `a+b`, full Q8 to factorized retained | 3.0830891369 | 5.5195898333 |

The exact dyadic data satisfy `||a+b||²=||a||²+||b||²+2a·b`.
The dot product is −30.5132712412 and the cosine is −0.6866861440.
Cancellation makes the total L2 smaller than either component, but
channel 178 instead reinforces (+2.7030687450 and +0.3800203919),
making the total max larger. Do not choose a rank or support from
either scalar alone or interpret `a` as pure pruning. No quality
threshold was applied.

The next integration gate is chronological, not a rerun of q56: a
bank fitted using row 56 becomes authorized only **after** stock q56
completes and its exact lease commits. It cannot safely replace that
same q56 call. In a separate private candidate, admit a reader at the
start of the actual next ordinary singleton (prompt-last q57), binding
the committed [0,57) bank generation and admitted q57 owner/stream.
Read only the old authorized bank, and stage exactly the original
current-row K/V as causal self (never add the unaccepted self into
the fitted basis). Compare native full, exact retained-plus-self and
factorized retained-plus-self on that one query using an independent
private backing. The stock gate and stock logits remain authoritative;
any missing self, mismatched bank epoch, or failed last-use event
must leave the stock route unchanged and forbid private backing reuse.
This next-query/read-boundary micro is distinct from physical
cross-stream reuse, joint module acceptance, and serving performance.

`q57_next_read.hpp` implements the private host-side boundary without
changing the q56 observer or its receipts. It admits only the exact
pending singleton 57 on the same bridge, sequence, rev 1, and captured
anchor layer 39; matches both caller and bridge-owned reserved spans,
and acquires the bank through its existing q56 authorization. It
requires exactly [49,57) and copies original post-RoPE K, original V,
and post-RoPE Q9 for the pending self slot, with no new factor fitting.
The helper has no writable native destination. The scoped friend is
not a new general pending read API. A retained immutable copy is not
authority: `still_current` checks the pending capability and exact
snapshot again before any future submission.

The next real wiring would call this adapter only after the verified
original q57 singleton store and its successful capture/copy inside
the owning uncaptured stream, then observe the stock singleton gate
separately. No Hachi host adapter can attest a device event from CPU
metadata alone. Do not broaden the q56 archive or its installed macro
scope to claim this upcoming q57 route; the adapter's regression is
only a host test.

`q57_same_support.hpp` now produces two detached CPU D256 vectors over
the **same nine positions [49,58)**. The reference reads original retained
K/V from the committed bridge. The other arm reads the immutable factor
bank, with no fitting at q57. Both arms append the same exact original
self K/V and use the same current Q9. The self score is computed once and
copied across arms; the self's softmax weight may nevertheless differ
because the other eight logits differ. The host regression gives only
self a nonzero test channel under uniform scores, so either omitting or
duplicating it fails; both comparisons return no result after lease discard.

The pinned `Qwen35::attn` shares the final `mul_sigmoid` call between
its two attention branches. The existing runtime profile rejects
`fdec_` and graphs; at native pos 57 / n=1 this goes through ordinary
stock Q8 `attend`, not q56's Q8 `attend_batch`. If another private
image is warranted, the same external wrapped gate can observe it,
but qualify `rows==16` at the gate, `n==256`, `g_stride==512`,
`one_gate==false`, exact owned `att_`/`qg_+256`, and the active
layer-39 singleton after its native store. q57's Q9 vector starts at
**scratch offset `9*256`**, not `(57*16+9)*256`. The original gate
always runs exactly once. This requires a separately explicit q57
predicate; do not silently widen the prior q56-only tap.

An eventual genuine q57 arm would answer whether the previous bank and
original self row can actually be joined under the real next-query
lease, ahead of the native gate, with original logits unchanged. The
already archived q56 shadow runs after q56 commit, so it has no live q57
lease, no pending self, and exercised the different batch branch. Neither
the current host vectors nor another q56 run substitute for that evidence.

The dedicated `HERD_HACHI_PRIVATE_Q57_OBSERVATION` image now wires this
path, in addition to the two prior q56 macros, and requires the distinct
`--q57-model-sha` command-line mode. Before arming it requires no
in-flight host copy, an idle non-quarantined producer slot, the exact
q56 immutable bank and q56's committed epoch. At the original q57 store
return, with successfully completed live capture and lease 2, it compares
the two private host vectors; failure does not bypass stock attention
or gate. It copies the stock gate input to a separate q57 pinned plane
on the same owned stream. The wrapper always forwards the original
gate. Both vectors remain private; the producer slot must be retired
and idle again, with exact accepted end 58/revision 2, before the driver
can keep them. No new recording is attempted while the q56 slot is in
use, and no asynchronously consumed bank backing is being reclaimed.

`check_q57_observation.py` requires the q56 prerequisite vectors from
the verified earlier archive, the separate q57 singleton record with
exact pending/self/retirement geometry, and all 33 unchanged original
cross-image logits. It recomputes q57 max/L2 from the three finite exact
serialized planes. As with q56, full Q8-versus-retained is not pure
pruning or same-packed comparison. Its combined synthetic check used
the real archived q56 and fabricated q57 only, verifying both positive
comparison arithmetic and rejection of a wrong pending range or
unretired event. No model execution is implied by that check.

## Observed q57 singleton

One guarded, corrected-dirfd q57 private observer ran at 2026-12-01
00:13:37 UTC, starting at PCI 0000:07:00.0 with 102,027,264 B VRAM in use.
The direct child, offline checker and supervisor all exited 0; the
manifest, unchanged model descriptor, all prior q56 planes, and
33 original native logits rows (32,778,240 B, exact archived cross-image
comparison) were independently verified. The native gate remained
authoritative. The private host computation observed the q57 pending
self and old committed bank in the same true layer39/Q9/KV1 singleton:

| Contrast at q57 | max abs | L2 |
|---|---:|---:|
| Native full Q8 → exact retained + exact self (mixed pruning and packing) | 1.8643526662 | 5.0686323073 |
| Exact retained + exact self → factorized retained + exact self | 1.6213397659 | 4.1399493372 |

From the same sealed bytes, the combined vector has max 1.1206204277
at channel 178 and L2 3.1928842995. The two signed component vectors'
dot product is −16.3178519155 (cosine −0.7776374611). Unlike q56, both
aggregate and worst-channel totals are smaller here. This does not make
either approximation independently accurate, show pure pruning, or
generalize to other queries. No rank comparison was run.

This is a host comparison in the actual chronological native path;
it is not a candidate device kernel, native output substitution,
same-packed parity, or formal quality/performance pass. The next useful
engineering gate is a separate bounded detached device candidate on the
same-shape synthetic prior bank plus original self, with explicit
same-support CPU oracle and authorized last-use retirement. Reusing a
model solely to replay this host join would not answer that question.

### Detached synthetic device candidate

`q57_detached_device_witness.hip` builds a fixed D256/nine-term detached
HIP candidate without linking the model or serving. Its eight prior
materialized rows and exact self are separate in the source. The fixture
uses an analytical uniform-old, double-weight self oracle over every
output channel. Under the same cooperative GPU guard, one future launch
can check two immutable output slots with one actually reserved delayed
reader, different writer and reader streams, event-bound retirement,
same-address stale reader refusal, known-retired slot reuse, and a NaN
in self rejecting candidate publication while preserving both the
previous candidate and a distinct stock fallback sentinel. The slot
runtime would exercise only this synthetic candidate, not actual model
factor fitting, bank lookup, deployed fallback, or performance.

The private writer only publishes after its exact recorded event and
result status; the reader retains a slot token until its own event
retires. No unknown HIP failure frees possibly live storage. The
fixture does not use or change the SAW provider. The exact pinned
witness ran once at 2026-12-01 00:16:18 UTC on PCI 0000:07:00.0 after a
fresh 101,986,304 B VRAM sample under the shared nonblocking lock.
Actual witness and supervisor exits 0, empty stderr, exact terminal
`HACHI_Q57_DETACHED_D256_DEVICE_PASS rows=8+1 heads=1 streams=2`, and
the sealed receipt manifest were verified. No model was loaded. Do not
re-run this synthetic witness to claim actual layer39 device residency
or live replacement: those require a separately owned, exact real
source adapter and independently verified device output.

### Real q57 detached-device join

`q57_detached_provider.hpp/.hip` adds a private source/result packet
interface and one-shot same-stream provider. The extra opt-in
`HERD_HACHI_PRIVATE_Q57_DEVICE_OBSERVATION` is allowed only with the
existing three private macros and requires `--q57-device-model-sha`.
The approved q57 store branch holds the immutable prior read through the
candidate's own terminal event. The provider uses one device packet,
one pinned packet and one system-scope event, queued copy → merge →
readback → event in that order. It uses the materialized FP64 bank
values without narrowing them, and the original FP32 pending self/query.
These are owned copies, not live engine pointers or a compressed device
resident bank. Failed or uncertain observation cannot yield a candidate;
uncertain retirement quarantines allocations instead of freeing them.

The stock wrapper always calls the original gate. A future guarded arm
would seal stock original, both CPU-support vectors, and the detached
binary64 device plane in one result, with all 33 original logits
unchanged. `check_q57_device_observation.py` verifies each finite
coordinate against the exact archived-in-that-arm CPU factor vector
under the fixed `5e-12*(1+|reference|)` FP64 arithmetic diagnostic,
not a model quality acceptance threshold. It also checks the independent
stock route/retirement and original row evidence inherited from q57.
One separately qualified real device observer ran at 2026-12-01
00:20:04.8016 UTC on PCI 0000:07:00.0, starting at 102,027,264 B VRAM.
It preserved the exact anchored model descriptor and all archived
q56 prerequisite and q57 stock/CPU vector hashes. All 33 original
native logits matched the separately verified previous cross-image
control byte for byte. Actual child, checker and supervisor exited
zero; the sealed manifest was independently checked.
The fourth D256 binary64 plane SHA-256 is
`3bfda478f4fd72c06c84cee554ab253e720f98bb0837c1dfdd1ac3c2e2204de8`.
Its independently recomputed maximum difference against the same
materialized CPU vector was `8.881784197001252e-16`, with L2
`4.090735705243881e-15`. This is arithmetic agreement of the detached
candidate, not its error relative to uncompressed native attention.
No stock output was replaced. The remaining execution gate is a
separately owned candidate-consumer handoff that can preserve original
output on refusal; compressed residency and formal model/performance
acceptance remain separate. Do not rerun this observation to claim them.

### Direct use of a compressed bank, without a rank sweep

The observed q57 device result used a detached **materialized** binary64
packet. At fixed eight D256 history rows and existing rank 1, materialized
K/V require 32,768 B; retaining both coefficient and basis arrays
instead would require 4,224 B (before IDs/metadata). One unchanged
FP32 query/self-K/self-V then gives 35,840 B versus 7,296 B payload,
or about 4.91× smaller, before struct/fence costs. These are byte counts,
not measured bandwidth, VRAM saving for all heads, or speed.

For each old row, factorized values can be contracted **after**
softmax: compute `beta = Σhistorical p_i A_V[i]`, then
`out = beta B_V + p_self V_self`. The native pending self remains
separate in both the normalizer and output, never in the fit.
For pre-RoPE K no single shared query×basis score suffices: each
absolute position rotates each coordinate pair differently. For
rotary pair `(j,j+h)`, precompute from one query and basis
`C_j=q_j b_j+q_{j+h}b_{j+h}` and
`S_j=q_{j+h}b_j-q_j b_{j+h}`. The row contributes
`C_j cos(theta_ij)+S_j sin(theta_ij)`; add the one shared
unrotated-tail dot, then multiply by that row's K coefficient.
With p rotary pairs this changes direct old-row K work from
`O(nD)` on an already materialized bank to `O(rK(D+np))`,
plus per-position trig or a bound position table. V changes from
`O(nD)` to `O(rV(n+D))`. Those are operation counts only, not
end-to-end speed. The optional two-plane FP64 rotation table would
cost 4,096 B at actual n=8/p=32, before sharing across queries/heads
with the exact same IDs and rotary policy.

`q57_factor_contraction.hpp` is the pure D256/rank-1 arithmetic
reference. Its targeted test compares explicit dense materialization
and per-row rotations, rejects the pending self in the retained
fit, and shows that incorrectly sharing one rotation phase changes
the result. It is not a bank authority or serving provider.

The private rank-1 bank now retains the **actual immutable fitted pair**
under the same publication ticket, before the exact transition consumes
that ticket. This is a companion to the materialized comparison bank,
not an attempt to recover factors from `HeadRows` or archived outputs.
The exact admitted read lease pins both representations; it preserves
physical head, ordered factor row IDs, source domains, qualified model
and rotary policy, sequence and revision. A new opt-in host arithmetic
entry checks those against the still-pending q57 lease and exact
materialized support, computes with the original self, and returns no
result on stale identity or failed finite operands. This adds no new
device call and changes no stock fallback. The one focused test verifies
the original shared pair is reused, that the actual rank-1 factor
payload is 4,224 B versus 32,768 B dense, and that the contracted result
matches the materialized host result and is unavailable after discard.
This is currently additional companion memory, not reduction to total
bank memory while both representations are retained.

A compressed device implementation can now consume those same exact
operands, compare against the existing dense reference once, and
intentionally account for arithmetic/transport changes, with no refit,
rank/support change or live serving replacement.

### Detached factor-direct HIP provider

`q57_factor_packet.hpp` and `Q57NextRead::pack_retained` give the
private device adapter a validated copy of the actually retained A/B
coefficient pairs, the fixed IDs and rotary policy, and the original
pending query/self. There is no re-fit, device/native destination,
or right to read an unaccepted general row. The new standalone
`q57_factor_device_provider.hip` contracts K with a shared tail and
row-specific split RoPE and contracts V via weighted coefficients
using one fixed rank, one packet, and one terminal system event.
The exact self remains separate.

The immutable configured copy extents include metadata and padding:
**7,336 B H2D** for the direct source and **2,056 B D2H** for the
detached vector and status. The existing dense implementation's
logical input is 35,840 B and currently copies its entire
37,896-byte packet in each direction. Direct-vs-dense logical input
therefore falls approximately 4.89×; the two actual configured
runtime transfers fall from 75,792 B to 9,392 B (about 8.07×)
because the direct method also copies only the result back.
No transfer timing or savings in total resident memory were observed;
the dense and compact host companions still coexist.

The single synthetic witness uses nonuniform historical
scores, absolute per-row RoPE, exact separate self, and a NaN at the
last self channel. It must agree across all 256 channels with the
existing CPU factor-direct reference (already verified against
materialized arithmetic), explicitly retire the rejected sibling,
and retain the previous detached result. It also refuses a second use
of the same event. This combines structure and arithmetic for the new
compressed provider, not a rerun of the earlier dense, two-stream
lifetime fixture. Its exact pinned image ran once, at
2026-12-01 00:26:50 UTC, after a guarded 101,986,304 B VRAM observation
on PCI 0000:07:00.0, under the shared nonblocking GPU lock. Actual child
and supervisor exits were 0, stderr was empty, and the sealed manifest
and terminal record
`HACHI_Q57_FACTOR_DIRECT_DEVICE_PASS rank=1 rows=8+1 h2d=7336 d2h=2056`
were verified. No model was loaded or timing claim made. This synthetic
proof does not verify the real pending lease's reduced packet transport.

### Real compact-path join

The explicit private `HERD_HACHI_PRIVATE_Q57_FACTOR_DEVICE_OBSERVATION`
image now selects the compact provider via the already verified q57
pending read. It is mutually exclusive with the old materialized
device-provider macro, and uses only
`--q57-factor-device-model-sha`. The accepted bank borrow and native
pending self remain live through the compact provider's own one-shot
terminal event. Stock gate and cache are still authoritative. The
same-arm dense **CPU** comparator remains, but there is no simultaneous
materialized GPU invocation in this image.

The compact marker seals the exact little-endian 7,336 B input packet,
the independent output plane, declared copy extents, and its comparison
binding. `check_q57_factor_device.py` reconstructs the dense CPU result
independently from the packet's FP32 Q/self and FP64 factors, checks
per-row RoPE and against the same-arm dense CPU output, and requires
all archived q56 and all three q57 host/stock planes plus 33 original
logits to match. The old materialized GPU artifact did not seal its
raw operands; matching host planes alone is not an operand proof. Its
device vector is not used as a cross-image pass condition.

The exact compact image ran once at 2026-12-01 00:29:47.5659 UTC under
the shared nonblocking lock, with PCI 0000:07:00.0 and 102,027,264 B
VRAM observed before launch. Actual child/check/supervisor exits 0,
sealed manifest, stable opened model descriptor, archived q56 planes,
all three archived q57 stock/CPU planes, and all 33 original logits
were verified. The exact compact input SHA-256 is
`362a9189deb20a2510026339287f546393cb9920df210cc289b41f8658f73f50`;
the F64 device result SHA-256 is
`620efc95534879d86e82a9384ef6b9bdccd00c88d214e79c6d336c6feb9cdfcd`.
Independent dense expansion from that exact packet agrees with device
max `8.881784197001252e-16`, L2 `3.173297736049455e-15`. The same-arm
materialized CPU comparison has the same max and L2
`2.814533616467350e-15`. The compact path configured 7,336 B H2D and
2,056 B D2H; it never invoked the materialized GPU provider. H2D/D2H
timing, true compressed resident bank, candidate output substitution,
and formal acceptance remain unmeasured.

### Exact selected-head projection input

The compact detached result is pre-gate and must not replace the
stock 4,096-cell attention input by itself. The new
`q57_projection_stage.hpp/.hip` prepares a separate, contiguous
4,096-F32 input **after the original 16-head gate has been queued**
on the actual owner stream. First copy all gated original heads D2D.
Convert the selected candidate to finite F32 (otherwise refuse);
overwrite only Q9's 256-cell range in the private scratch, and invoke
the exact stock sigmoid gate helper on that slice with one head and
gate vector `(qg_+256)+9*512`. The original 16-head gate is unchanged
and still runs once; the extra one-head call touches private scratch
only. The original `att_`, `qg_` and `ao_` never alias the alternate
allocation, and the whole stock and alternate inputs are independently
read back after a checked writer event. Only the chosen head may differ:
1,024 selected bytes versus 15,360 untouched bytes, including signed
zero. Nonfinite, mismatched or unretired input cannot be selected.

The pinned `Qwen35::attn` has the exact external post-gate
`Engine::lin(const Dev&, const float*, float*, int, const void*, int)`
call at that boundary. The new opt-in wrapper matches active layer
39/position 57/one row, exact owner and real stream, receiver, the
weight object `&block.wo`, native `att_` input pointer and `ao_`
output, null quantized input and zero quantized rows. Bind exact
current q57 lease and fail on missing or repeated qualifying call.
Call stock `Engine::lin` **once** with the chosen input; every other
call passes through. The helper
`q57_projection_choice.hpp` issues a choice irreversibly. A cleanly
refused preparation can select stock only **before** that call.
Uncertain retirement must close the private observation rather than
pretend stock fallback is safe. A failed consume or post-launch
failure never launches a second stock projection. The selected scratch
is lent before the real projection and held until a distinct exact
same-stream consumer event retires. D2H proof is diagnostics-only
and excluded from timing claims.

The CPU-targeted selector test checks a signed-zero mutation on an
untouched head, nonfinite selected data, aliasing, a foreign weight,
clean preselection fallback, and rejection of a duplicate instead of
late fallback. The HIP stage and ABI seam were checked without loading
the model or running GPU. The new private, explicitly selected
`HERD_HACHI_PRIVATE_Q57_PROJECTION_OBSERVATION` image uses
`--q57-compact-project-model-sha` and both exact linker wraps; it
requires the compact factor provider and excludes the older dense
device provider. It borrows the selected projection pointer once
and after that original `Engine::lin` returns records and retires a
distinct actual consumer event. The stock exception path does not
retry the already chosen projection. No production image installs
these wrappers.

A future actual private selection run must seal the two full F32 projection
inputs from their **actual** independent device readbacks, prove all
15 untouched heads and output pointer ownership, and record exactly
one original projection plus the consumer retirement. Because a
true selected-head replacement can legitimately change downstream
logits, it cannot require exact output equality as a substitute for
this structural check; report model quality separately against an
approved original control. The bounded independent
`check_q57_projection.py` uses exact bit slices for those 15 heads,
validates complete finite downstream logits, and reports their
byte relationship to the original without a quality threshold.
No quality gate or timing was measured here.

The exact private projection image ran once at 2026-12-01
00:36:36.4169 UTC on PCI 0000:07:00.0 (102,027,264 B fresh prelaunch
VRAM). Actual child/check/supervisor exits were zero. The anchored
model descriptor stayed exact; all scoped prior q56/q57 pre-gate
vectors and compact source/device digests matched the approved
archived shadow. Both actual 4,096-F32 device readbacks were sealed:
stock SHA-256 `10b2d860d57bef176ae8b3630feaaebb979f368e71ebc6530c6d93c189cddbcc`,
selected SHA-256 `814e46416224e09f1b836fb594d357c08430d89c943cac931737788c35e109c3`.
All 15 untouched heads were bit-identical; all 256 selected Q9
coordinates changed. Exactly one original projection consumed the
separate selected input and its actual consumer event retired.
All 33 resulting logits rows were present and finite (32,778,240 B,
SHA-256 `57d2e2908f329fce3ca644edd0db4131eef08494061d0d237377d0b489190527`),
and their bytes differ from the archived original. This is structural
qualification of one opt-in private replacement, not a stock or
production default, numerical quality pass, compressed residency or
formal performance claim. Do not repeat it to extract statistics
already answered by the sealed selected/original logits.

The prelaunch wall-clock observation above is file metadata, not
terminal time. The sealed device observation carries monotonic
value 49382669832214; local archive filesystem metadata recorded
actual child wait result at 00:36:49.674877755 UTC and supervisor
exit at 00:36:51.659919312 UTC. Those timestamps describe distinct
stages and are not themselves bytes in the manifest.

An offline pass compared the complete existing selected/original F32
rows, preserving the same forced tokens and order. Directional
`KL(original || selected)` over the full vocabulary averaged
5.32851656e-6; max 1.75841046e-4 at q57. Top-1 matches were 33/33
(q57 token ID 271 in both). Exactly 32 rows had identical logits;
only q57 differed, with maximum absolute logit delta 0.4129695892.
The replaced operation is after the cache write in final layer 39,
so persistence into later queries was not tested in a representative
earlier layer. These are diagnostic observations, with no invented
threshold or conclusion about serving quality.

The smallest architectural issue for generalization is **actual
compressed residency across accepted epochs**, not another q57.
The current factor pair coexists with a dense host comparison bank
and its device packet is transferred per diagnostic call. A separate
typed resident head representation should allocate/share immutable
A/B plus row IDs/rotary only, upload at committed publication (not per
query), and keep original stock storage as fallback. Future compact
queries need only their live Q/self and row-policy metadata. The
resident handle must carry exact engine/sequence, K/V domains, physical
head, epoch/revision and device/context; prepared writes cannot be
visible and retired old readers govern actual device reuse. Start
with the smallest model-free two-epoch proof of a real compact input
slot: fresh version published while an old reader is reserved,
incorrect epoch/pending suffix refusal, and safe slot recycling only
after its own last-use event. This is a different resource boundary
from the already verified detached output buffers and requires no
q57/model replay to design.

### Model-free compact input slot witness

`q57_resident_factor_state.hpp` and
`q57_resident_factor_witness.hip` implement the distinct input
boundary. The typed synthetic acceptance owner binds engine and
sequence generation/slot, layout generation, committed coordinate
and revision, provider incarnation, active device, and layer39/KV1.
Only the exact accepted monotone next epoch may publish after its
own producer event. A reserved reader retains the precise old
slot and event token even before enqueue, and event completion
alone does not release its loan. A stale/foreign/new query cannot
acquire the old slot or reuse its outstanding event. The combined
fixture reserves the first reader, publishes the second committed
image, reads the old compact state on a separate stream, requires
both completions before a safe actual scratch rewrite, and discards
that rewrite without a third publication. It then reads the second
accepted slot after reuse. Pending metadata and stale reader tokens
must be refused. It keeps the exact original projection observation
separate and does not repeat attention math.

Exactly **4,264 B H2D** are configured per factor upload (two
published versions plus one discarded reuse write in this fixture).
A reader stages only **3,072 B H2D** of new native-shaped Q and self
inputs; the immutable factors stay in their device slots. The
current witness's **24 B D2H** is an ordered fingerprint of the
complete factor/query contents plus exact endpoint, not an
attention result. Two slots account for 8,528 B of compact factor
payload before device allocator overhead; neither this witness
nor its transfer counts claim actual engine compressed residency,
storage elimination, or speed. The exact built model-free witness
ran once on PCI 0000:07:00.0 under the shared nonblocking lock after
the fresh 101,986,304 B sample at 2026-12-01 00:41:49 UTC. Its
real child and supervisor exited zero, stderr was empty, pinned
source/image and terminal marker and sealed manifest were verified.
The old factor/query fingerprints survived publication of the second
version, and real device backing reuse was admitted only after exact
reader event **and** loan release. No model was loaded and no output
replacement or performance measurement was performed.

### Accepted-resident adapter for the real q57 boundary (compile only)

The new `q57_resident_adapter.hpp` and
`q57_resident_provider.hpp/.hip` use the same `InputSlots` checks
with actual one-shot system-fenced factor uploads and per-query
launches. The private `--q57-resident-factors-model-sha` variant
matches the original accepted q56 publication's exact immutable
factor metadata and ticket (sequence, base/frontier, lease and
serial) **after** the original producer slot retires. Only then it
uploads one 4,264 B factor payload. This actual first lease is
[0,57); the small typed gate explicitly admits that one empty-to-57
transition, then only native-admitted, same-owner +1 revisions at
the next singleton. It does not invent a committed 56-row ancestor.

The q57 query acquires the exact old epoch and still-live original
read; only 3,072 B of Q/self are uploaded for it, then the common
factor-direct kernel returns its 2,056 B result/status. Compile/link
does not include the older dense or one-shot full factor-packet HIP
provider in this variant. The full 7,336 B packet remains a host
diagnostic seal and is never transferred at query time. The two
physical input slots, writer system events, and separate consumer
event plus host loan remain required for a later exact accepted
refresh. The API can publish that next actually accepted
factor epoch; the current fixed real driver only creates the q56
bank and does not yet wire a second accepted fit.

This is compile-only. Existing physical input-slot results qualify
the synthetic old-vs-new lifetime, not the real adapter's kernel
run or simultaneous two accepted native snapshots. The new image
does not replace stock projection, claim generalized model quality,
eliminate the CPU materialized reference, or measure speed. A
future authorized arm needs a separate resident receipt checker
that verifies the actual upload schedule, typed read scope, factor
proof packet and unchanged stock evidence; no equivalent model
run is needed to prepare that checker.

### Combined resident input + exact one-head projection (compile/CPU only)

The separate `--q57-resident-project-model-sha` image composes the
accepted resident q56 publication and retired resident q57 read with
the existing exact post-stock gate/projection selection. No detached
packet or dense device provider links. It still runs the original gate
and selects only the detached, audited q-head 9 floor for the one
original projection when the exact existing checks pass. No upstream
or default mode is modified.

`check_q57_resident_projection.py` requires exact 4,264 B publication
and 3,072 B query configured payloads, distinct writer/reader retirement,
the archived exact stock floor and factor operands, independent dense
arithmetic reconstruction, 15 byte-identical heads, one original
projection/retired consumer and 33 complete finite output rows. The
offline test reused archived raw planes with a relabeled marker strictly
for parser coverage, not as resident runtime evidence. The pinned
executable passes CPU exact-fd preflight: the production token reader
opens both sealed roles under the inherited dirfd and reaches an
intentional exclusive-output refusal before any model read or HIP.
No device was used. The pending claim is one real composed q57 arm,
not two model runs, improved quality/speed, or a second native epoch.

Observed once on 2026-12-01: the actual child finished at 00:50:04.013
UTC, checker and supervisor at 00:50:06.047/.048 UTC, all zero. The
shared lock guarded PCI 0000:07:00.0 and fresh 102,027,264 B VRAM.
The accepted resident publication/read and selected projection
qualified in the same arm; same-packet independent dense max error
was 8.88e-16. The actual projection floors showed 15 untouched heads,
256 changed selected cells, and one original projection with retired
consumer. Its 33 finite logit rows match the already archived prior
nonresident selected arm byte for byte, not the original unmodified
stock output. Sealed run manifest SHA-256:
`735e32ae9e7c63e7b358a24871cbfbb6decc3d6fe80f3281dc9e134b31d3c07a`.
No second native factor epoch, general quality approval or performance
conclusion follows from this one scoped result.

### Static go/no-go: skip native work versus give dense storage back

**Compute seam exists; current arm is not a speed candidate.** The
pinned HIP `qwen35.cpp.o` has an undefined external `strata::poly::attend`
reference. The ordinary non-ring singleton path in
`Qwen35::attn` (upstream `qwen35.cpp:1225`) calls it **after** Q
norm/RoPE and `attn_store`, and **before** the all-head gate and
projection. A private linker wrap can pin this precise call (owner,
layer/call, committed epoch and pending self, device/stream, Q/out
pointers, geometry and Q8 descriptors); stock is chosen **before** any
alternate launches. If eligible, the alternative must submit a
15-stock-head subset plus the compact Q9 and write the complete pre-gate
floor without calling full native attention. Later failure cannot
rerun stock after releasing backing or exposing partial output.
The seam is not universal: flash decode can bypass this symbol, prompt
uses `attend_batch`/flash, and ring/batched/guessed modes have other
read paths; any such mode must fail closed for the private route.

**A naïve 16→15 argument change is wrong.** Native `attend`
(`kernels.cu:4114+`) computes integer group size
`n_head / kv_heads`; 16/2 is 8, 15/2 is 7. Q9 shares KV1 with the
other seven Q8–Q15 heads. A credible compute-only path must preserve
the KV0 group of eight, explicitly map KV1's seven original query
indices with original row/scale strides (not pretend packed D256
rows), and scatter the original Q slots. The native D256/group-8
register kernel is selected by `per % 8 == 0`; the 7-head case would
need an indexed implementation or fallback kernel and cannot assume
native rounding or cost. Native group-8 reuses some cache reads; saving
one head's arithmetic does not retire its group's bytes and can lose
to extra launches, synchronization/readbacks and weaker grouping.
Future execution is warranted only for a separately compiled subset
path that can statically show the all-head kernel is not called and
account for extra launches, with a 15-head unchanged check; another
post-gate arm cannot answer it.

**Dense release is blocked under this unchanged native ownership.**
For this HIP/Q8 route `Qwen35::alloc_caches` allocates one contiguous
row-major array per K codes, K scales, V codes and V scales per layer,
each row containing *both* KV heads. The remaining seven KV1 queries
still require exactly those bytes; so do optional whole-layer
attention paths, and `save_card_rows/load_card_rows` serialize/restore
both heads using fixed row addressing. A compact resident slot/event
does not own those allocations; `Engine::kv_alloc` may allocate the
full buffer, otherwise `vmm_unmap` removes whole suffix pieces only,
and `trim_card_kv` uses one whole-cache trailing row frontier, not
historical holes. Readiness is therefore necessary but insufficient:
only after **every** future reader/writer of the candidate backing
(no 7 stock siblings, no fallback, capture/refit, snapshot/restore,
prefix/speculative/batch/graph/ring/staging references) is routed or
refused, all already-issued touches have a retired event and released
loan, and the region is independently freeable/page-isolated, can it
be released. Exact-native fallback after dropping lossy bytes requires
lossless backing elsewhere or must be disabled before commit; a
different representation is not native fallback. No such
representation/reader or allocator contract exists in the private
q57 hook. Releasing a slice, lying about row stride or tail trimming
is not an acceptable substitute.

For scale only: one D256 Q8 head costs 2*(256+8*2)=544 B/row; eight
literal rows are 4,352 B. The current retained binary64-factor
publication is 4,264 B (88 nominal B less), and reserves two such
slots (8,528 B), while native KV and other scratch still coexist.
Dropping rows [0,49) is a separate approximation, never a lossless
saving. Therefore the currently demonstrated feature has **zero
native KV released**, and no net engine residency or speed claim.
This is static inspection of the already pinned binary/source; no GPU
or model rerun.
