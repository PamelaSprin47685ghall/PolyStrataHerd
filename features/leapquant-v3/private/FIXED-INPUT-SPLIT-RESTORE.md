# Private fixed-input GDN split/restore runbook

**Status:** A private detached full-precision transplant of the frozen layer-0
stock path has been verified against the retained-state control. The existing
default-off model observer itself does not expose kernel pre-gate values or
perform split replay or restore. Do not point this recipe at the installed
service or treat it as permission to change live state. No sealed inputs,
quantized restore or quality pass.

## 1. Freeze a single independent input experiment

Use one disclosed engineering fixture and one actual ordinary Sage Qwen35
GDN layer (the current exposed fixture is layer 0, 58 prompt IDs plus 32
fixed IDs). Require HIP serial text, cap 128, no graphs/batch/speculation,
draft/window activity, split devices, ring, or alternate GDN block route.
Verify one exclusive seam if a private observer is used. Pin actual model,
executable, input files, runtime/device, expert count and cache identity,
layer, generation, and tensor dtype/strides/order. Capture projected raw
convolution input, the output-gate input, alpha/beta preactivations,
and native convolution and gate weights once. Hash the exact consumed bytes;
passing tokens through two differently scheduled full-model runs may change
their internal inputs, which is not a fixed-input comparison.

One native paired image has `B.past` (3 × (2×16+32) × 128 = 24,576
float32 values) immediately followed by `B.s` (32 × 128² = 524,288).
Keep native axis order and both plane digests. Do not substitute already
convolved QKV if claiming convolution-history coverage. A separate
post-convolution recurrence witness must pin the normalized Q/K/V, gate and
decay bytes and be labeled separately.

## 2. Split-vs-whole comparison

1. Start both isolated layer runs from the exact same cold paired image.
   With identical input rows 0–56, use ordinary native work in one 57-row
   call vs. calls of 19 and 38. Establish the actual stream and endpoint
   before accepting each captured artifact. The split endpoint at position 19
   may be checked with an independent prefix-19 run; the unsplit call does
   not expose that midpoint. At shared position 57, compare both planes and
   readouts. Whole and split compose the same token transitions on the whole
   pair in exact arithmetic. That does not guarantee HIP bit equality:
   track dispatch, arithmetic, and which comparison differed.
2. If a private kernel witness really provides the linear pre-normalization
   recurrence readout, compare it under fixed Q. Do not relabel native
   `gated_` (already downstream of normalization/gating) as that value.
   The model's 33 rows of 248,320 logits are a distinct end-to-end witness.
   Full model comparisons require both runs to reproduce the complete prefix
   for all other layers and KV, not just to load a single-layer pair.

## 3. Future controlled restore (not implemented here)

Under separate authorization and a separate non-production harness, restore
only the exact whole-arm position-57 pair into a fresh compatible **isolated
layer**. Use one checked ordered transfer for the validated full pair and
require producer/consumer completion and a byte-exact paired readback
before continuation. Do not use the potentially different split-arm pair.
Continue that layer and the unchanged whole-arm twin on the identical
remaining inputs (one prompt token and 32 forced tokens in the disclosed
fixture), with no new approximation or codec, and compare fenced readouts
and paired final state. Record the attempt, arm/role, position/phase,
layer/generation/geometry, device and stream, completion, and each
initial/final plane digest. A full-model variant would first have to make
both copies agree at the accepted frontier on untouched state and KV; this
recipe does not enable any write on a live model.

A wrong timestamp (p19 as p57), same-sized different GDN layer, mixed
`B.past` from p57 with `B.s` from p19, or correct-looking data from a
rejected suffix can all be finite and pass shape tests. Reject them using
exact endpoint metadata, independently recorded byte pins and stream
completion ordered after accepted work. A mismatch in state bytes read back
after restore is not a numerical tolerance issue. Keep output files and
receipts distinct by attempt, preserve operational failures, and do not
replace a completed attempt to improve its result.

## Dyadic CPU witness

For fixed normalized K/V and gates, a one-column transition
`s' = d*s + beta*k*(v - d*k^T*s)` has state-difference operator
`M = d*(I - beta*k*k^T)`. With finite data, `0 <= d,beta <= 1` and
`||k||₂ <= 1`, its aligned eigenvalue is `d*(1-beta*||k||₂²)` and
its orthogonal eigenvalue is `d`. If K is zero, all directions use d.
The norm bound for post-transition injections adds each injection norm
weighted by later d values, plus the initial perturbation norm weighted by
all d values. Compare a fixed linear readout via Cauchy–Schwarz. A changed
normalized tensor, convolution input, gate or codec source endpoint is
not the fixed-input experiment; to call a codec effect an injection,
measure or certify it against the same pre-codec state and exact endpoint.
FP rounding requires a separate residual.

```sh
g++ -std=c++17 -O2 -Wall -Wextra -Werror -pedantic \
  -fsanitize=undefined -fno-sanitize-recover=all \
  features/leapquant-v3/private/fixed_input_recurrence_test.cpp -o /tmp/leap-fixed
/tmp/leap-fixed
```

### Scope of the host admission fixture

`restore_admission.hpp` models admission of observed p57 bytes, **not**
permission to execute a write. The caller supplies independently pinned
whole-arm bytes and expected identities for two distinct roles: unmodified
whole and restored twin. Each plane and completed record must bind the
experiment pin, role/run, layer, generation, device, stream, recording, and
exact position; the external harness must separately establish those facts.
In particular, the completion flag is not a substitute for a successful
recorded event observed after its paired operations. The spans are immutable
host buffers whose lifetime is owned by that harness.

Validate identity, event/authorization, exact sizes, and non-overlap of all
six spans before comparing. A failed structural preflight reports zero byte
comparisons. Otherwise compare both observed source planes and both twin
readback planes independently against the same whole-arm evidence and include
byte/mismatch counts; accept only if all four match exactly. The pure check
does not write any state, independently authenticate evidence, establish
linearizability of a real device transfer, or establish any other layer's
state. A successful result is not an assertion about full-model logits.

```sh
g++ -std=c++17 -O2 -Wall -Wextra -Werror -pedantic \
  -fsanitize=undefined -fno-sanitize-recover=all \
  features/leapquant-v3/private/restore_admission_test.cpp -o /tmp/leap-restore-admission
/tmp/leap-restore-admission
```

### Frozen projected-input artifact contract

`split_input_contract.py` is a host-only checker for a future isolated fixed-
input transcript. An externally pinned JSON plan fixes model/executable/input/
profile digests, native layer, source projection producer endpoint, and
distinct role/run/generation/stream identities for the future whole and split
arms. The fixed tensor bundle is eight exact little-endian float32 files:
`proj` (57×8192), `z` (57×4096), `alpha`/`beta` (57×32 each), native
`conv` (8192×4 channel-major taps), `dt`/`a` (32 each), and `o_norm` (128).
The first four are captured **before** convolution or gate transforms.
Do not use already transformed gates (the native step mutates them) or
claim frozen input from token IDs alone. Sample dimensions and tensor
layout are checked against actual finite, stable raw file bytes.

The checker derives exact input slice digests from those frozen bytes for
accepted half-open windows `[0,57)` and `[0,19),[19,57)`, requires new
ordered event recording numbers, and checks the complete paired checkpoint
digest chain across the split. Pinned `conv4_silu_body` and the bulk
`conv4_state_kernel` retain the last three raw projected inputs per channel
in oldest-to-latest order, physically `B.past[channel][3]` (not a flat
row-major `[3][8192]`). Therefore the checker independently derives exact
expected `B.past` digests at p19/p57 without floating-point operations.
A stale p19 payload at p57 is a correctness failure. Both p57 paths have
the same structural B.past expectation; the final B.s digest equality is
reported only as a declaration and never used alone as a native comparison.

```sh
PYTHONDONTWRITEBYTECODE=1 python3 features/leapquant-v3/private/split_input_contract.py \
  --plan PLAN --plan-sha256 INDEPENDENT_PIN --tensor-dir FROZEN_FILES \
  --transcript OBSERVED_WINDOWS
```

Any provenance, execution, accepted-window or event fact claimed in that
transcript still belongs to the independently witnessed private runner.
This tool does not read native runtime artifacts by default, authenticate
state images, establish GPU possession/completion, install a hook, or
perform a native write or restore. The supplied proof is limited to the
admitted input bytes, the expected convolution history and a well-formed
transcript; it is not a formal or quality pass. Synthetic negatives are in
`split_input_contract_test.py`.

### Uninstalled native projection capture adapter

`qwen35_projection_tracepoint.{hpp,cpp}` isolates the two actual endpoints
needed to produce that bundle. Pinned Qwen35 `gdn` first enqueues
`lin_pair(wqkv,wz)` and `lin_pair(alpha,beta)`, calls the host
`conv4_silu` wrapper, then `gdn_step` (which mutates gate scratch), then the
output projection. The ordinary no-snapshot convolution call therefore
identifies the live, **pre-convolution/pre-gate** scratch without rerunning a
projection. In the admitted shape, borrow its input pointer (equals
`proj_`) and the engine's separate `z_`/`alpha_`/`beta_`, and take
`conv` from its checked weight argument plus `dt`/`a`/`o_norm` from
the same pinned native block. `B.past` is only checked as the original
convolution's state pointer; this observer never copies into it.

The wrapper admits only cold, single-sequence [0,57), selected GDN layer,
context 128, exact tensor shape, Q8, frozen 9,500 experts, and disabled
speculation/graphs/alternate sequence modes. A selected ordinary convolution
must match the exact engine, stream, block, input/output pointers and native
stride. Queue eight device-to-host copies to one bounded owned staging span
(737,024 float32 cells) on **the original stream** before invoking its
original convolution. Their source lifetimes follow from stream ordering:
the two projections precede the copy; the native gate mutation and later
layers' scratch reuse follow it. The wrappers verify all 30 ordered ordinary
GDN callbacks, each with exactly one original convolution; there is no
fallback if an expectation fails. Check true end position and successfully
fence the original stream (a non-logit eval alone is not a fence) before
checking finiteness and copying the exact bytes into an immutable host
snapshot. The snapshot reports origin/run/generation/device/stream, selected
call identity, end position and 30 native calls. Its caller-assigned capture
serial is **not** an event claim; an export must independently bind successful
fence status, the eight stable files and the authenticated external plan.

The adapter alone has no registrar, GPU launch or state-write path.
Compiling it against the pinned signatures does not prove that either call
is intercepted in an actual engine; see the separate private executable
below for linker and method-entry evidence. The CPU mock delays the queued projection, copies, mutation
and reuse to show the pre-gate bit patterns (including signed zero) survive,
and rejects omission, duplicate/wrong-stream calls, incomplete sequence,
unsuccessful fence and nonfinite capture.

### Separately linked projected-input replay

`projected_input_replay_main.cpp` has no server, default model or production
hook registrar. It admits only the exact disclosed 57-token projection
prefix (the first 57 token fields from the separately pinned
exposed 58-token prompt), one 9,500-expert request, layer 0, cold cap 128,
one ordinary native eval, and a fresh output directory. The source prompt
file is consumed via the bounded canonical token reader with its built-in raw
SHA-256 pin. The explicit model must be supplied by the isolated runner; it
is loaded by descriptor and checked for descriptor stability, not rehashed.

Only the Qwen35 GDN method is a Dobby target. Standalone host preflight
checks the Itanium member pointer and untouched sixteen-NOP entry, and all
four native/wrapper addresses must be distinct. Do **not** patch the global
`conv4_silu` host method. The matched native Qwen35 object contains undefined
PLT32 relocations for it; the private link binds those calls to the
`__wrap` implementation via GNU `--wrap`, while `__real` binds to the
native definition from the pinned HIP object. Post-link disassembly
confirms three wrapped ordinary calls and no direct call to the original in
the Qwen35 GDN method. The separate batched sequences call is unchanged
and excluded by runtime admission. A volatile pointer-load preflight
also checks that an ordinary link reference reaches the wrapper.
An active capture verifies the exact native call shapes and forwards the
original; it does not route unknown calls into ordinary production.

The host snapshot is exposed only after the stream fence. The private
exporter writes the eight little-endian f32 files and typed source
`receipt.json` into a sibling staging directory, then uses no-replace
directory publication. It refuses a preexisting destination and cleans
staging on handled failure. This is atomic local visibility, not a
power-loss durability guarantee. A trusted runner must require actual
exit zero, the matching `LEAP_PROJECTED_CAPTURE_DONE` marker, native
9,500-expert FNV, and separately hash/pin the resulting tensor files before
interpreting them with the split-input contract. The current receipt's
process-local capture serial is not an HIP event claim.

The private executable was built through a focused exact-lineage relink.
Its CLI preflight negatives all reached the intended CPU-only rejection;
none opened a model or installed a hook. The synthetic exporter regression
checked an incomplete snapshot, all eight known sizes, then a no-overwrite
collision. This is staged build evidence, not a device capture or restore.
No shared CMake target was added for this relink.

### Offline validation of projected-source capture

The independent checker is `projected_source_verify.py`. Its two SHA-256
arguments must come out of band: pin a job-specific operator policy before
launch, and pin an independent supervisor record after actual process wait.
Use the policy fields from `projected_source_verify_test.py`, with a unique job
name, the approved model digest (not the synthetic digest in the test), and
the unchanged pinned runtime profile. The supervisor must independently bind
that job to the launched executable, model (including proof the opened model
is the pinned file), prefix, link lineage/runtime, and fresh output directory.
It records real wait status and hashes of combined stdout+stderr and all nine
named outputs. Do not synthesize supervisor evidence from the candidate log,
or repin a failed or modified run. The offline verifier compares the model
identity to both independently supplied records; it does not itself open the
model or authenticate provenance other than by the caller-supplied pins.

```sh
python3 projected_source_verify.py --policy POLICY --policy-sha256 POLICY_PIN \
  --process SUPERVISOR --process-sha256 SUPERVISOR_PIN \
  --exe STAGED/herd-leap-project-input --prefix STAGED/prefix.csv \
  --link STAGED/link.json --log MERGED_LOG --output CAPTURE_DIR
```

Exit 0 emits a frozen-source descriptor based on actual inspected raw bytes;
exit 2 emits no descriptor. The staged image emits aggregate GDN count,
process-local engine/stream identity and a fenced boolean, not individual
GDN/conv call identities or any native HIP event record. Therefore the
descriptor marks those unattested; it is not yet a split-plan admission.
In particular never turn the capture serial into a HIP event recording or
claim f32 finiteness can distinguish shape-correct data relabeled by the
producer before the independent supervisor hashed it.

### Uninstalled host split/whole driver

`fixed_input_host_driver.run(frozen_tensor_metadata, raw_tensor_bytes, operator)`
validates the eight actual immutable f32-le streams, then requests exactly
whole [0,57), split [0,19), split [19,57). Both starts receive zeroed paired
planes. The continuation receives exactly the independently returned p19 pair.
The host reconstructs B.past at p19/p57 directly from the last three projection
rows in channel-major oldest-to-latest slots; it never accepts only a matrix
hash. Returned B.s and pre-output-gate readouts must be complete finite bytes.
The report hashes each observed endpoint and sliced input and gives exact
binary agreement, first differing cell, changed cell count and max absolute
difference for paired final states and concatenated rowwise readout. Signed
zero differences are observable even with zero max absolute difference.
An exact/diagnostic result does not qualify a candidate for delivery by itself.

A future borrowed native adapter must have independently pinned operator/model
and row/layout identities, preserve pre-gate raw input bytes, start from the
specified scratch-only pair, use pinned native convolution and recurrence
including its gate transforms, capture readout before output norm/gate/proj,
and synchronize all returned bytes to the exact submitted endpoint. It must
not mutate live Qwen state or call this evidence full-vocab logits. Whole and
split arms could have distinct floating-point reduction/rounding; nonzero
differences require diagnosis. Host causality checks can disprove incorrect
B.past, but equal B.s bytes from an untrusted/fake adapter do not prove the
native recurrence ran. The bundled tests intentionally use synthetic outputs.

### Standalone stock HIP conv4/GDN bridge

`native_frozen_gdn.cpp` links the independently rehashed exact matched native
control's `poly/kernels.cu.o`. It calls ordinary `conv4_silu` and stock
`gdn_step` with no snapshots or state pointer from any model. These window
sizes all take the native conv parallel rows/state path (threshold 16).
Two private cold device state pairs are allocated, and the split p19→p57
continuation retains its same device allocations without any restore.
Mutable gate scratch is copied from immutable raw gates on each call. Both
state planes and readout are queued D2H on the same private stream, followed
by one checked event and stream synchronization per window. The fused
`gdn_step` overwrites recurrence readout in-place through `gdn_out_kernel`;
the exposed output is **post RMS normalization and SiLU gate, pre W_o**.
Neither the intermediate pre-norm readout nor logits are exported. This
tests stock kernels, not the optional Qwen GDN MMA dispatch.

The standalone CLI accepts only an explicit device and exact f32 epsilon bits:
`leap-stock-gdn --standalone-stock-gdn DEVICE EPS_F32_HEX FROZEN_PACK FRESH_OUTPUT`.
The approved source must independently pin its model-derived
`attention.layer_norm_rms_epsilon` f32 bits; the projected source receipt
does not attest it. The host-only `native_frozen_gdn_bytes.pack` checks
frozen inputs before pack generation. Use clean environment, an authorized
idle device, an immutable pack, fresh output, and an independent actual exit
0 plus exact completion marker. Output is 2,113,536 LE f32 in three
consecutive records [0,57), [0,19), [19,57) of B.past, B.s, gated output;
`native_frozen_gdn_bytes.compare` diagnoses observed exact/byte and numerics
after that independent admission. Cold/start and continuation identities are
implementation bindings, not separate start-plane readbacks.

The exposed-model frozen layer-0 input was later qualified by the projected
supervisor (57 rows, 737,024 finite f32; independently pinned model and
actual exit zero). At the stated epsilon and on the guarded gfx1030 device,
whole [0,57) and retained split [0,19)+[19,57) agreed byte-for-byte in
both terminal planes and independently in both readout windows. This is
a stock recurrence split result on this exact input, not a restore result.

For a separate detached transplant, start with the admitted p19 host copy
of both planes, obtain an independent fresh nonaliasing destination, and
overwrite a known different buffer state. Queue the two H2D copies and
two disjoint D2H readbacks on the exact private stream, and retire that
recording before any continuation. Export both post-import p19 readbacks,
then p57 B.past, B.s and all [19,57) gated readouts. Externally bind the
retained control and new artifact to exact process completion and SHA pins.
`native_frozen_gdn_transplant.audit` rejects either wrong imported plane
and evaluates the complete continuation separately from the terminal pair.
Its host tests are synthetic only; raw equal bytes alone cannot attest
fresh allocation, actual transfer, an exact event, or that this operator
executed. A future private device candidate must provide that evidence.

### Exact Sage epsilon metadata qualification

At upstream `d62dfacbe185dfbb447e79c5fb1091ae189afc64`,
`engine.cpp` assigns `rms_eps_ = shape_f("attention.layer_norm_rms_epsilon")`.
`meta_in` first uses the canonical architecture-prefixed key;
`gguf_reader.hpp` reads GGUF FLOAT32 (type 6) into a float then exactly
promotes it into the metadata double, and `shape_f` converts it to float.
`Qwen35::gdn` passes that float to the stock kernel.

`sage_eps_qualify.py` read only 10,944,187 metadata-prefix bytes from the
local exposed Sage file (no Engine open). Observed architecture `qwen35moe`,
canonical key `qwen35moe.attention.layer_norm_rms_epsilon`, type 6, raw
little-endian bytes `bd 37 86 35`, standalone CLI argument `358637bd`.
The observed prefix SHA-256 is
`bcd93fe3ac7c209678af38b4b7f9d0dc32e58f65800dd019b3d17a329edd6230`.
Supply it through `--metadata-sha256` to reject same-size metadata
substitution. Whole-file SHA was not computed here. The wrapper must also
require the independent projected supervisor's full-file pin
`6d1d51f92eb52b1c0b31353962810dc92384f9bce0051e681eca1464e7545f97`,
and tie this header path/descriptor to that verified immutable file. Compare
descriptor stamps against a trusted whole-file hash-time stamp if available.
The existing supervisor digest is not itself proof of file identity for
another path or of no intervening edits; require trusted local immutability
or rehash later if that safeguard is unavailable.

The repository-side host comparator also localizes actual readout comparisons
by [0,19) and [19,57) independently. Its first absolute row is zero-based, and
the first differing readout channel is flattened within that row. The common
frozen gate-input hashes bind source bytes, not the native gate intermediates.
A synthetic dyadic one-component witness starts split continuation with a
unit state perturbation, retains 1/2 at the first continuation readout, then
applies zero decay to end with an identical state pair. Separate synthetic
prefix perturbation verifies both windows are independently localized.
The witness makes no claim about Sage's particular finite gate values.

### Passing a fixed-input error envelope through the output gate

The pinned stock `gdn_out_kernel` in `src/poly/kernels.cu` launches one
block per token and value head, thus 32 groups of 128 for this witness.
It computes `o / sqrt(mean(o²) + eps) * o_norm * SiLU(z)`, with shared
layer weights and a channelwise gate. The fused kernel's FP32 operations
and rounding are not included in the following real-arithmetic reasoning.
For one group set r(x)=sqrt(eps+||x||²/d) and a=o_norm·SiLU(z), with a
identical between both arms. Then the output error in L2 is at most
||a||∞·||x−y||₂/sqrt(r(x)·r(y)). Appending sqrt(d·eps) to x and y gives
vectors u,v representing the two RMS operations as unit normalization
followed by projection and rescaling. Their normalized squared distance is
(||u−v||²−(||u||−||v||)²)/(||u||·||v||). Dropping the nonnegative subtraction
and applying the diagonal multiplier norm gives the envelope.

The known epsilon alone permits pre-multiplier gain about 1000; this
is a sharp worst-case scale near zero, not measured on Sage. The
`fixed_gate_rms_bound.py` host utility evaluates this formula and a
two-channel synthetic example, with 1,024 additional deterministic
checks. Applying the better local factor requires separately captured
paired pre-RMS groups or trusted denominators and the actual common
fixed gate/weight products. When those are missing, don't infer local
gain from the existing terminal and post-gate artifact: report those
direct observed differences. This adds no quality threshold.

To catch launcher naming errors before allocating a GPU slot, run
`projected_invocation_preflight.py --model MODEL --bundle PRIVATE_PARENT/leap-exposed-projection-p57-v1`.
This checks the canonical basename first, output freshness, the private
parent, regular-model pathname (not content), and the frozen supervisor
package. It prints shell-quoted argv but does not execute it, create a directory,
or authorize GPU use. Use the printed argv only after the independent idle
and model authorization checks; the real supervisor still full-hashes all
inputs and enforces its own unchanged policy.
