# Private q400 V2 same-run provenance boundary

## Start from the archived evidence

The checked q400 V1 archive has two independent arm logs, actual zero exits,
complete paired logits, a byte-parity result and a file manifest. The observer
log records the single causal support [0,401), its kept/dropped intervals,
16 omitted masses, and aggregate kept/full max/RMS. It has no sidecar,
per-head deltas, or oracle tensors. Existing parity proves that the original
output stayed unchanged; it cannot recover the unobserved oracle values.
Rechecking or rerunning an equivalent V1 observer cannot supply those data.

The V2 checker verifies exact vocabulary, schema and support against the
supplied V1 log, equality of repeated aggregate and mass fields, plausible
head summaries, and aggregate recombination. Identical scope/masses and
aggregate values do not identify a process or a set of head outputs. In
particular, a same-shaped sidecar with a different first maximal channel can
pass this layer of checks. Treat this as a scope boundary, not a defect in
the V1 result or a claim that any substitution occurred.

## Cheapest sufficient binding for a future planned observation

1. **External admission.** Before launch, independently pin a deterministic
   policy document (model SHA and matching stable local descriptor, exposed
   token IDs and raw and LE32 hashes, pinned observer/control image and
   relevant link/runtime operands, CPU oracle implementation/version,
   q400 identity/scope, and established device/guard configuration). Pin
   the checker implementation as well. Reuse verified descriptors and
   original artifacts at the same exact effective configuration rather
   than rehashing the model or running a duplicate control by default.
   For a reused control, keep its prior immutable receipt independently
   pinned; never label its process as part of the new observer run.
2. **Same-process output capture.** The external runner makes a fresh
   private directory with an exact approved inventory and launches only the
   reviewed observer image. The observer holds a single live accepted
   report, emits unchanged V1 text, and writes one sidecar derived from that
   exact report only after original logits have been written and closed.
   Failure or missing output means refusal, not an empty or reused sidecar.
   Run identifiers in the child output are useful diagnostics, not proof.
   The runner independently captures stdout/stderr, actual wait/termination
   status, and opened executable/input identities across launch. After the
   direct producer is retired, it snapshots the exact regular-file
   inventory and content digests with bounded stable reads, rejecting
   symlink/hardlink/role aliasing, duplicates, mutation or missing files.
   Bind the observer log, logits, sidecar and outer wait evidence to one
   runner-owned run ID and policy SHA. Keep an independently obtained pin
   for that supervisor receipt; self-hashes in a child file and a manifest
   created by the child cannot attest origin.
3. **Two independent checks, correctly ordered.** Only after validating
   outer policy/process/file binding, run the unchanged V1 pair semantics
   over the pinned distinct control/observer logs and logits, requiring
   actual successful exits, exactly one q400 observation, and 33 finite
   byte-identical original output rows. Then run the V2 consistency
   checker over the pinned *observer* log and sidecar bytes from the
   validated inventory. Read both from the same stable artifact snapshot
   that was hashed; pathname reopens without stability verification can
   check different bytes. A complete, stable bundle with inconsistent
   metrics is still rejected; a perfectly consistent sidecar outside that
   bundle is not attested.
4. **Optional numerical recomparison, not a prerequisite for provenance.**
   If a planned diagnostic actually needs independent verification of
   the reported head extrema or tie locations, retain two exact ordered
   finite little-endian f32 arrays from the same accepted report: kept and
   full pre-gate, query head major [16,256], total 32,768 bytes. Pin them
   as additional same-observation artifacts. An independent CPU checker
   can recompute max, RMS and the lowest maximal channel from these bytes
   and keep the existing numerical consistency allowance for reduction
   order. These arrays are downstream of the same oracle; they establish
   recomparison, not correctness of the oracle's score/support derivation
   or independent omitted masses. Testing those would require separately
   attested packed Q/K/V and masks, an actual different evidence question.

Do not use a control with matching output bytes as the origin of the
observer sidecar. Do not claim independently recomputed coordinates if only
the sidecar and V1 transcript exist. None of these checks enables a sparse
replacement, changes an acceptance threshold, or justifies a new model run
solely to retrofit telemetry into the archived V1 sample.

## Offline implementation

`stage3_q400_same_run.py BUNDLE --policy-sha256 PIN --supervisor-sha256 PIN`
accepts exactly `policy.json`, `runner.json`, `observer.log`,
`observer.logits.bin`, `observer.heads.json`, `control.log`, and
`control.logits.bin` in one private same-user directory. The two CLI pins
must be obtained independently of the files' declarants. The supervisor
record asserts actual observed input/image/configuration pins, an
observer-only oracle implementation pin, and wait results matching the
approved policy. For a reused control it points to the approved
archived supervisor receipt, and the two copied control artifact hashes
must agree with the independently approved policy. Fresh control instead
needs its own distinct run ID and wait. The verifier takes a single bounded
snapshot, checks outer identities, then reuses V1 and V2 checkers over those
same bytes. The success marker says **original shadow only**.

This is the offline half: it does not create those trustworthy supervisor
records, authenticate arbitrary self-supplied digests, reopen the model,
measure GPU synchronization, or recompute the missing oracle arrays.
The party admitting the checker must independently pin the actual verifier
and its two imported semantic checkers; this offline check cannot attest
its own executing code.
There is no verifier-ready historical bundle or new observer runner.
`python3 -B features/bfla-v2/private/stage3_q400_same_run_test.py` is a
small synthetic outer-envelope fixture; it never launches either arm.

## Acquisition design: reuse the Leap pattern, not its scope

The existing q400 V1 executable verifies each opened token artifact against
both the pinned raw hash and the parsed LE32 hash, then feeds those retained
IDs to the engine; no input pathname is reopened for the evaluation.
Its model, however, is passed by pathname to `Engine::open`. Its READY
record attests expert configuration and fixture identities, not the opened
GGUF or executable. The historical shell hashes images and checks model
metadata and logs externally, but did not bind the executed image through
its opened descriptor or capture a V2 sidecar. Do not upgrade that archive
into a supervisor receipt.

The fixed Leap projected-source supervisor already offers the right
acquisition mechanics: bounded stable opens, exact execution of an opened
ELF via `/proc/self/fd/<image-fd>` and `pass_fds`, a held directory FD
plus basename for path-taking inputs, inotify checks for namespace/write
changes across launch-to-wait, one actual wait and exclusive output
creation. A BFLA supervisor can stay small by following that recipe with
only fixed approved image/argv/environment constants. The V2 reader
remains offline and assumes the supervisor's expected digests are supplied
independently. Do not implement a generic command runner merely to share
this code.

- Open the approved single-file GGUF, record the exact device/inode/size/
  mode/mtime/ctime descriptor, and reuse an independently pinned streamed
  SHA only when that exact descriptor matches a stable approved prior
  observation. Recheck descriptor identity across the child wait. Use
  `/proc/self/fd/<parent-dir-fd>/<gguf-basename>` for the model under the
  same-user trusted namespace, with a watch on the anchored basename.
  Refuse shard expansion: `Engine::open` uses `Shards`, which may open
  additional derived paths from GGUF split metadata. This acquisition
  recipe only attests one verified single-file model. No new whole-model
  hash merely because a previous digest was published by another trusted
  branch; rehash only for a genuine descriptor/pin gap.
- Hold the exact executable descriptor throughout use; file hashes checked
  by name alone before launch do not identify the image executed. Treat link
  operands and loader resolution as separate provenance. Pin declared
  actual library paths/profile with approved runpath and explicit
  environment, not just the built binary's DT_NEEDED names. If the actual
  mapped runtime files cannot be established under those assumptions,
  record the loader as unattested rather than converting a build manifest
  into an actual-loading proof. A mismatched executable, input identity,
  route, or GPU guard fails closed before qualifying any output.
- Launch into a separately precreated `0700` output staging directory
  using only the narrowly approved role/image, `DEVNULL` stdin, an
  exclusive supervisor-owned combined log FD, explicit cwd and clean
  environment. Enforce the existing cooperative idle-GPU guard around
  any actual device execution; no poll. Capture real zero normal exit
  from wait; never trust READY/DONE as process status. The child V2 source
  must reserve a fresh output path for the sidecar, retain exactly one
  scoped report, and write it only after the complete original logits
  close. Fix exact file object identities, roles, and bounded sizes into
  the supervisor record after retirement. A self-reported name or child
  manifest does not identify the resulting object.
- Stage the offline seven-member bundle only after the observer/control
  source outputs are retired, independently pinned, and recopied as
  private regular files if necessary (no hardlink aliases). Independently
  confirm the already-approved archived control's configuration and
  digests before reusing it. Bind the new observer ID to its one log,
  logits and sidecar; preserve the archived control's separate original
  supervisor identity. Compute the final supervisor pin out of band.
  No subsequent numerical check may reopen paths instead of using the
  same pinned snapshot.

This is scoped to a trusted private runner, consumer, image and local
filesystem, not adversarial same-UID writes, unobserved mappings, child
descendants with inherited output access or racing privileged modification.
Treat an untrusted dependency, suspicious watcher event or lost watch as
unknown/refusal, not failure-safe proof. No new BFLA observer/supervisor
runner or model launch follows from this source review.

`stage3_q400_model_binding.borrow` implements the model identity portion
without launching a process. It borrows the independently pinned
`bfla-q400-stable-single-model-v1` record (streamed file digest, attested
single-file metadata and exact descriptor), compares the current regular
file descriptor with the full prior stamp, and offers the fixed basename
under the inherited directory FD. It returns no accepted evidence until
normal context exit rechecks the anchored object and drains the Linux
change watch. A reused hash is not itself a proof that the consuming
binary opened this pathname or that the prior receipt truly streamed
the file; the isolated trusted caller still must provide those facts.
The direct synthetic test uses tiny files, not any GGUF, process launch,
GPU or full regression:
`python3 -B features/bfla-v2/private/stage3_q400_model_binding_test.py`.

`stage3_q400_process_binding.borrow_image` supplies the fixed ELF
selection portion. The only staged roles are `bfla-q400-observer-v2`
and `bfla-q400-control`. The supervisor must place reviewed copies in
its private stage and supply independent image digests. The helper hashes
the held nonaliased regular file, confirms a little-endian x86-64 ELF
executable header and owner execute bit, then lends the opened
`/proc/self/fd/<image-fd>` and exact `pass_fds` tuple. Both inode
stamps and the anchored basename change watch must survive normal context
exit. The header guard confirms shape only; the separate SHA approves
the particular image, and neither guarantees runtime loader resolution.
`exact_wait` converts raw Linux wait status only for the exact expected
child PID, refusing stopped/continued/invalid statuses and reporting
signals distinctly from normal exits. It does not itself obtain
`waitpid` evidence; a future trusted fixed entry point must do so and
hold both borrows, device guard and output ownership across the wait.
Synthetic header and raw status cases are exercised without executing
an image: `python3 -B features/bfla-v2/private/stage3_q400_process_binding_test.py`.

`stage3_q400_acquisition.acquire` composes these pieces for the fixed V2
observer with a reused, independently pinned control. Before lending
either input, the private bundle must contain only policy and control,
with the exact approved control hashes and both expected control
artifacts. The trusted supervisor supplies child PID and one actual raw
wait observation paired with observed metadata; wrong or repeated wait
cannot close the transaction. The same held bundle directory is used
for post-wait stable collection, which requires complete observer
outputs and unchanged pre-existing bytes. Exact supervisor receipt bytes
are available only after both input stability guards exit cleanly; the
helper does not publish or independently pin them.

This assembly neither launches/waits on a child nor owns its log FD,
verifies runtime mapping, or establishes a trusted launcher. It still
requires a narrow external caller to acquire actual process and I/O facts
and publish/pin the receipt. Numeric V1/V2 evidence remains the separate
offline validation step. The tiny fixture deliberately injects synthetic
observations and substitutes only the length scale; a structurally valid
synthetic outer receipt still fails q400 semantics. Run only
`python3 -B features/bfla-v2/private/stage3_q400_acquisition_test.py`.

## Fixed preflight checklist before any observer launch

1. The previous independently initiated SAW q51 job retained a successful
   full streamed GGUF SHA check, its launcher pinned that exact expected
   digest, and the retained before/hashed/after lines agree. Their
   format is GNU `stat %d:%i:%s:%y:%z`: device, inode, bytes and time
   stamps with timezone and nanoseconds. Preserve the independent pins for
   the known launcher, archived manifest and relevant artifacts instead of
   rehashing 14 GB. Compare that verified tuple to the current exact
   held descriptor without reading GGUF bytes; a path with the same name
   is not enough. Timestamp decoding must preserve nanoseconds, including
   the timezone conversion. This old log has **no** historical mode,
   owner, group or link-count values. A trusted bridge can explicitly
   attest today's full descriptor, mark those fields as newly observed,
   and rely on exact historical ctime match and trusted host semantics
   (those changes would change ctime). Do not present reconstructed
   current values as historical recorded fields. No automatic conversion
   of the old report to an independently issued receipt is included.
2. For this exact pinned engine, `Engine::open` always constructs
   `Shards`. If effective split count is greater than one, that
   constructor requires the basename suffix `-00001-of-*.gguf` before
   opening derived names. The previously verified real q51 replay
   successfully loaded the fixed non-shard-suffix model with that code.
   Given qualified old launch and engine pins, this is evidence that
   this exact file used no derived shards in that run, independent of
   its raw GGUF metadata value. Keep the same non-shard basename when
   borrowing the model and cite that separate evidence; do not claim
   the archive recorded a raw GGUF split count. If launch or engine
   ancestry cannot be qualified, leave single-file proof unresolved.
3. The existing q400 observer is **V1**: exact argv has four pairs
   `--model`, `--prompt`, `--forced`, `--out`. It prints the sole
   q400 observation from the accepted report mid-replay and closes
   the original logits at the end. It cannot write the V2 sidecar.
   The V2 header is only an exporter; a fixed separately pinned native
   entry point must preserve that V1 transcript and original schedule,
   reserve an additional fresh sidecar output in the admitted bundle,
   retain exactly one previously accepted q400 report, and write that
   sidecar only after successful original logits close. Failures must
   give nonzero exit even if the earlier V1 observation exists. Do not
   invent a V2 flag or rename the old binary into an approved V2 role.
4. Feed the observed, independently pinned prompt/forced pair into that
   future entry point; no need to regenerate fixtures. Its native token
   reader uses `O_NOFOLLOW` on the final pathname component. Passing
   `/proc/self/fd/<token-fd>` directly therefore fails even though the
   file is otherwise valid. Use the held parent directory plus unchanged
   basename, potentially one shared directory FD for both inputs;
   retain exact raw and parsed identities at load. In contrast, the
   staged ELF is executed by its verified opened fd under
   `/proc/self/fd/<image-fd>`. Capture effective configuration and real
   wait externally; code never declares runtime/library observation merely
   because link operands match. Use the already independently pinned
   original q400 control only when its effective schedule/configuration
   and durable log/byte pins are qualified.

The separate V2 native entry now stages at build time with
`stage_q400_entry_v2.py FRESH_DIRECTORY/stage3_q400_replay_v2_main.cpp`.
It verifies the exact original V1 source SHA and unique transform sites;
the original source and images are unchanged. The staged observer
requires the same four input pairs followed by
`--heads-out observer.heads.json`, and its `--out` must be
`observer.logits.bin`. Both names are relative to the verified private
bundle cwd. Argument and exclusive-sidecar tests use C++ only; the
generated observer TU is syntax-checked with the existing private
compile flags and is not linked or executed here.

The transform serializes exactly the live accepted q400 report already
used for the unchanged V1 transcript. It retains bytes privately until
the replay reaches position 8192 with all 33 native output rows and
successfully closes the original logits stream. Only then does it
create the sidecar exclusively through a held directory FD, and flush
and close it before emitting original DONE. Refuse startup if either
output already exists, and do not overwrite a later name collision.
Close/write failures give a nonzero process result; some unsuccessful
runs can leave an unqualified partial artifact, which never admits a
supervisor receipt. A separate trusted launcher, new linked binary and
actual run/descriptor/loader evidence are still future boundaries.
No model reads, replay, GPU, or fabricated prior receipt were needed.

`stage3_q400_launch_plan.prepare` now builds the sole descriptor-only
observer argument vector, inherited descriptor tuple, private bundle cwd
and clean environment. It rejects a configuration pin differing from
either the fixed profile or the independently pinned acquisition policy.
The shared fixture directory is held once; both token paths use its
inherited descriptor and exact basenames. Raw/LE32 token identities and
stable opened files are checked before and after the held scope. The
already retained exposed pair matches both approved identities, so no
fixture rebuild or control replay is part of this planning step.

No launch, child status, or loader mapping is inferred from this plan.
The remaining handoff is the approved trusted caller: attest the earlier
full-file SHA against the current exact descriptor, qualify the control's
archived origin in policy, hold the single GPU lane, collect stdout/stderr
into its own exclusive log, and obtain real wait/effective/runtime evidence
under signatures. Do not fill those claims from argv strings or the old
link manifest. This pure preparation and its synthetic tests do not read
any GGUF bytes or execute the linked HIP ELF.

## Historical control: exact scope of what can be reused

The prior mixed-suite q400 bundle's manifest has SHA-256
`fd9114255a02da114bd2bbcc8a2a10abeb769ec38365752c2a5a8dd6757de957`.
It pins the original control log
(`65c226fbb875fd95ec655bcc5950f7cf54a0211f27c1106f83f28ac3ba976ac3`),
logits (`30d6bc73cd4ff7a91183926f24c364c828255f326b1584c6a71821ba358b7d4b`),
zero exit line, prior model and image checksum log, and the start-time
GPU guard. The log independently records exact token identities, expert
count/placement, native Q8_0 and 33 samples at position 8192. The old
control image's expected digest is
`243c175a3022dfac9b77645784a5e72d5fbb212017c0e0ff6716a742d7b638f3`.
These facts are useful for original-output comparison. The archived q400
directory has no supervisor receipt with a held model/exec descriptor
or actual mapped-library identity. The archived checksum log verified
file names before the run, not the descriptors opened by the child.
The mixed manifest records finished artifact bytes, not actual process
loader facts. Another SAW replay's stable model descriptor proof can
support reuse of the current file SHA but cannot retrospectively fill
q400's opened-image/mapped-library evidence.

The precise blocker for a strict `control.mode=reused` policy is an
independently admitted *original provenance reference* meeting the
control requirements. Neither this note nor the old manifest qualifies
as that supervisor reference automatically. Continue to preserve the
archive as scoped diagnostic evidence, not as a drop-in control source
for a strict claim. Do not solve this by renaming the old manifest.
An external authority could choose a separately scoped legacy-control
claim with its gaps explicit, or seek qualifying custody for only the
affected control. It is not a reason to repeat the old matched observer.

Also separate loader evidence from launch-plan evidence in any future
supervisor. Exact inherited image FD, authorized config and a real wait
are necessary but cannot establish mapped dependencies. An independently
bound mapping snapshot at an explicit producer milestone can attest
what is mapped at that boundary; it does not by itself rule out later
lazy loads or alias substitution. Never set the strict runtime pin from
ELF strings or the link-time operand manifest. Accordingly no
executable supervisor was wired to run against this incomplete control
or to fabricate a successful runtime receipt.

## Separate legacy comparator and one proposed readiness boundary

Use two separate result fields in any future assessment:

- `legacy_original_output_byte_comparison`: compare the separately
  pinned, archived 33-row control as a raw byte reference against the
  *new* observed original output. Require independent admission of the
  new fixed image/cfg/fixture, actual zero normal wait, its own complete
  artifact snapshot, the exact archived log/logit pins above, unchanged
  V1 semantics and V2 sidecar internally bound to this new observer.
  Byte parity is scoped to the original shadow-only route and this
  fixture. A pinned V1 archive need not be or become an input process
  of the new observer. No requested rerun is inherent in this claim.
- `strict_same_run_binding`: keep `not-satisfied` for the pair while the
  archived control lacks independently admitted strict process custody.
  Do not feed the legacy manifest into the current strict verifier's
  control receipt field. An actual new observer run could establish
  same-process custody of its own log, logits, and sidecar; it cannot
  promote the older comparison arm. Synthetic parser success cannot
  fill either actual result field.

The current linked V2 observer emits READY after native `Engine::open`
and fixture attestation, before patch install and replay, but does not
wait there. Its READY log is not a barrier. A future isolated, separately
pinned V2 acquisition image can use two dedicated supervisor-owned pipes:
after the existing READY milestone and fully flushing its original log,
write one fixed protocol byte to the sole designated ready FD, then
perform one blocking read for a one-byte continue value from the other
FD before any q400 patch or eval. The Linux parent observes readiness
once with a bounded deadline, binds the same pidfd from its trusted spawn,
acquires the same child's mappings/descriptors while it remains paused
(no periodic sampling), either releases it or refuses and reaps it, and
retains the runtime snapshot together with actual terminal status.
False EOF, extra or wrong protocol bytes, early child exit, deadline,
or missing permissions fail closed. The actual device/caller approval and
guard remain preconditions, not something established by readiness.

Pinned upstream `Engine::load` owns the live `Shards` in `gg_` and its
POSIX `GgufFile` keeps an opened readonly fd and a private readonly mapping
for its life. The existing launch plan inherits the GGUF parent directory
FD, **not the GGUF file FD**. Therefore the trusted paused-parent capture
can compare a child model FD's kernel stat identity plus read-only fdinfo
flags and the child's maps entry covering the model file, against the
independently verified parent's unchanged descriptor. Merely observing
the name or an inherited descriptor is insufficient. The parent should
own actual reads of `/proc/<child>/maps`, FD metadata and executable
identity rather than accept text supplied by the child.

`stage3_q400_boundary_maps.py` is only the offline parser for this
boundary: with independently supplied descriptor identities, it checks
the exact file-backed executable mapping set at one instant, refuses
unexpected/writable/deleted executable files, and requires complete
private readonly model mapping plus a separately observed readable model
FD. Its tiny synthetic fixture does not read any actual child proc path.
The future trusted caller must bind library inode identities to hashes
of held approved files, establish actual captured process identity and
stable Linux proc access, and separately qualify any late/dynamic
dependency or non-file-backed executable mapping evidence if broader
loader scope is required. One pause cannot by itself prove libraries
loaded after it, identify transient loads before it, or justify the
strict continuous runtime digest. No barrier/image launch or GPU
activity follows from this design.

The fixed readiness code is now separable and opt-in:
`stage_q400_ready_v2.py` stages a new exact-source transformed observer
without modifying the earlier V2. It calls the narrow pipe helper just
after the same READY flush and before patch/eval. Neither readiness env
var means no pause; one missing or invalid descriptor is refused. The
parent `stage3_q400_ready_parent.py` holds one bounded event-driven
rendezvous and pidfd and permits one release only after the inspection.
`stage3_q400_ready_capture.py` then reads the parent-acquired kernel
executable/maps/fd mappings from the exact paused child, not child-supplied
text. The harmless fixed CPU fixture demonstrated one actual child with a
4-byte readonly private mapping and one release; it did not load a GGUF or
HIP runtime.

Use `verify_required_mappings` for a narrow observation: require actual
mapped file identities for the declared image/libraries and exact model,
and return other executable mappings explicitly as unqualified. Hold and
independently hash the required library descriptors beforehand (e.g. exact
staged hipBLAS and HIP runtime files), compare device/inode at READY, and
do not set a strict loader digest from the scoped result. The exact-set
check remains available separately and is not weakened. The two env
descriptor values are runtime roles, not reusable numeric constants;
include the optional READY protocol in any approved observer profile
alongside fixed plan configuration rather than hiding them outside it.
The future trusted fixed runner still owns actual authorization, output
log FD, wait, and publication. A failed, unobserved, or unqualified pause
leaves the result ineligible; the legacy comparison's scope is unchanged.

### Current launch preflight refusal

The retained independently streamed model SHA still agrees with the
current before/hashed/after device/inode/length/mtime/ctime tuple. The
regular model file is mode 0644, but its containing directory is mode
0775. The current held-parent/basename admission deliberately rejects
group-writable parents. Do not relax that rule, change the user's
directory permissions, create a second model copy, or rehash the
weights as a workaround. No HIP image was invoked at this refusal.

A future separately approved path can pass the held **model file FD**
rather than relying on a shared child's basename namespace, provided
the precise fixed native loader using that FD path and no shards is
qualified. Linux `GgufFile::open` uses ordinary readonly open and so
can in principle follow `/proc/self/fd/<model-fd>`, unlike the token
reader. This is not the current launch plan. Its READY checker must
exclude the inherited source FD itself when proving the child's
actual model open and capture a distinct readonly descriptor plus the
same private mapping; token inputs remain parent-dir FD + basename.
Only after policy/launcher are updated and exact arguments rechecked
should the authorized single observer be considered again.

The direct path has now been prepared without a model read or HIP
execution. `stage3_q400_direct_model.borrow_file` verifies the archived
SHA-success log and exact historical stat tuple (timezone and full
nanoseconds), requires the same currently opened nonaliased readonly
regular file, and lends an exact readonly model-file FD. Current
owner/mode/map identity remains separate from historical evidence.
`stage3_q400_launch_plan.prepare_direct_ready` admits this separate
observer config, including the dedicated READY pipes, at profile pin
`a204721e8cf70a971f8b3858614c83e8d169cbd46f993259049ccf231a0a6c33`.
Both token arguments still use the trusted fixture directory and fixed
basenames. READY kernel acquisition excludes the inherited source FD
from usable loader-open evidence and requires a distinct child-opened
readonly FD plus the matching complete private map. A standalone
harmless CPU child reopened a 4-byte source held by FD, paused for model
analog FD/map validation, then resumed and exited zero. The live model
descriptor/profile combination also passed no-exec staging. No model
permission change, new full-file hash or actual observer run followed.
