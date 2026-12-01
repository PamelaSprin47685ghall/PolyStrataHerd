# Isolated native SAW observer replay glue (not installed)

`native_saw_observer_glue.cpp` accepts borrowed original Qwen35 attention
and store trampolines. It does not resolve them, install replacements,
select a module, create a driver, read a model, or run the GPU. Compile
against the pinned native source with `-fno-access-control`. The only
supported replay shape is the exposed `sage-p1-short.json` fixture:
19 prefill inputs without logits, the prompt-last singleton with logits,
then 32 forced singleton inputs with logits (accepted endpoint 52).
The scope checks exact literal IDs, phase, position, row count and
logits expectation before calling native `eval`; it retains the
existing 128-row native cap.

The private adapters bracket every expected attention invocation and
permit its exact original store call once. Only after the store returns
is native post-RoPE FP32 K/projected FP32 V borrowed on the same stream,
peeked into an independent packed shadow using the previous capture
contract. Original native state and output stay authoritative. All ten
exact layer receipts plus a completed exact native endpoint are required
to advance the shadow frontier. No first or partial layer/prefix can
be published. An unmatched callback, invalid source or unresolved GPU
retirement makes the isolated observer terminal; a native caller must
not continue after a shadow error. Retain affected storage if completion
is unknown. This does not run the shadow attention reader or replace
logits; allocator recognition and real scratch lifetime remain untested.

Before an eventual private registration is considered: resolve both
exact target addresses against the pinned private image, verify distinct
non-null identities, prove the process's actual resolved selection is
empty (including unrelated patches), and validate pinned runtime profile,
two original trampolines, fixture and preallocated independent resources.
The exclusive pure preflight and replay scope are host-tested, but no
installer is provided by the glue itself. An installer must serialize checks
and any patching as one exclusive operation, have an exact recovery path
if the second installation fails (otherwise terminate the private
process before eval), and reject any later conflicting registration.
Do not treat the test's supplied pointer list as proof about the real
registry. Do not use a product launcher, serving environment, other
private observer targets or the actual GPU until separately authorized.

## Standalone entry and installer source

`native_saw_observer_main.cpp` admits CPU-only `--preflight-only`, or exactly
`--out FRESH_FILE` for a future authorized device session. The latter uses
only the compiled exposed fixture and pinned local single-file model path;
the external harness must independently verify the immutable model SHA-256,
select/authorize an idle device, and record executable/library identity.
The entry itself checks regular-file size and passes the already-open model
descriptor to the native loader instead of reopening the original path.
It requires exactly `STRATA_GPU_EXPERTS=9500` with no other
`STRATA_*/HERD_*`, loader preload or audit override. It does not provide a
server, arbitrary model/phase/IDs, or dynamic module selector.

The standalone image is to be linked only with pinned native objects,
explicit SAW private sources, the detached Dobby library and required
runtime libraries, not the product core/registrar or an existing product
launcher. CPU preflight only resolves the exact two native member entry
addresses, verifies they are distinct and disjoint from replacements, and
requires the pinned sixteen-byte x86-64 NOP windows, without opening a
model, allocating GPU memory, or calling Dobby. At actual startup both
windows are checked again after native effective profile verification and
bounded isolated arena allocation, then installed synchronously as a
single owning pair. Any installation/trampoline failure (including half
installed) terminates the isolated process before any eval.

Only original attention and store produce native outputs, and each
shadow capture is bound to its completed accepted step. Success is 33
full finite native logits rows and position 52, with successful stream
fence, `fsync`, close and terminal `SAW_OBSERVER_DONE`. The raw output
is not a successful receipt without that marker and exit 0. Hooks do
not outlive the observer: the private process exits after that one replay,
and any post-install failure is terminal without unwinding to another mode.
This is a capture witness, not an output replacement or a shadow attention
score test. No hook installation or model/GPU replay was tested during build.

## Same-image byte-parity pair

The current private source also admits exactly `--native-out FRESH_FILE`.
This lane uses the **same executable**, fixed fixture, matched requested
and attested effective options, position phases and native eval fences,
but does not construct any shadow arena or observer and never enters
the installer. It checks both pristine native byte windows before and
after replay. It is a same-image unpatched native arm, not a Dobby-free
binary. Existing observer-only artifacts are not reused as either arm.

A future individually authorized runner must pin this same image SHA for
both executions, externally check the immutable model's actual SHA-256,
pin the ROCm runtime/device/environment, use disjoint absolute fresh
output paths, and retain stdout/stderr/exact exit journals per arm. The
driver records the bound executable and model file identities, pinned
model hash declaration, output inode, effective options and exact phases.
The preflight-only CLI still never opens the model or invokes HIP/Dobby.

The staged `native_saw_pair_receipt.py` checker never launches anything
or opens the model. From the isolated transcripts it validates matched
model identity, executable identity plus supplied digest, exact 9500
expert fingerprint, effective options, 34 scheduled span receipts and
all 340 distinct ordered observer layer receipts (none in native).
After exact terminal markers and exit 0 journals it checks distinct
regular output inodes, complete size and bytes. A valid checker result
would demonstrate unchanged native output under this one fixture,
not packed shadow quality, cap admission, a generic or production path.
