# Private native Qwen35 Sage capture observer

`qwen35_capture_observer.cpp` is an opt-in translation unit for a later
exclusive registrar/driver. It is not linked by product/default builds,
does not claim a shared seam, and never installs a hook. A future private
registrar must supply genuine original `Qwen35::attn` and
`Qwen35::attn_store` trampolines and give this observer the sole install
ownership of those resolved addresses for the process. Do not compose the
observer with another reader/store hook without an explicit dispatcher.

The observer checks the loaded one-sequence Sage profile with cap/row cap
128, ten full-attention layers, frozen expert count, resident native Q8,
no split, ring, images, graph, alternate attention, or speculation.
`eval()` reserves the complete interval. Within the native call it
accepts the full-attention layers in order and invokes native attention
and store exactly once; it never selects attention output or modifies
native store contents. It rejects missing, repeated or misidentified
callbacks and exact interval/profile violations.

Immediately after the native store, the observer queues the pinned
native `head_norm_rope` with rotation width zero onto separate HIP
scratch: the pinned kernel takes its RMS/weight-only branch for each
channel, with no inverse rotation or inferred pre-RoPE data. It copies
that pre-RoPE K, original V and actual native post-RoPE K, plus actual
post-RoPE Q once on the configured anchor, to bounded pinned staging.
Copies fence on the original stream before the one-layer staging or
source scratch can be reused. Per-exposure staging: 256 KiB device
norms, 2.75 MiB pinned host (128 × (3 × 512 + 4,096) float elements),
plus the existing 9.5 MiB bridge spool at cap. This implementation is
deliberately synchronous and does not qualify throughput.

At the end of the native eval the observer requires exact engine
position and complete layer coverage. It successfully records the
system-scope event after the original work, fences the stream once,
observes the exact ticket's event, then commits the captured frontier.
No bank is built or published by this observer. It detaches the ticket
and retires the event with no pending consumers, and emits one capture
receipt. Failure makes the observer terminal and discards/poisons an
uncommitted capture. Destruction will not free possibly targeted buffers
if device identity or stream drainage cannot be verified; a failed
private process must exit. The engine must outlive the observer.

Evidence: isolated pinned Sage/HIP translation-unit compilation plus
strict UBSan CPU bridge/event orchestration regression. No Dobby
installation, real device capture, native-output parity, bank
publication, restore or service admission follows. Next: exclusive
registrar and short nonsealed native-off/on replay with complete receipt
validation and output equality/tolerance on the unchanged native path.

Focused reproducibility commands from the repository root:

```sh
g++ -std=c++20 -O2 -Wall -Wextra -Werror -DSTRATA_USE_HIP=1 -D__HIP_PLATFORM_AMD__=1 \
  -fno-access-control -include third_party/upstream/engine/include/strata/hip_compat/cuda_runtime.h \
  -Ifeatures/hachiware/include -Ifeatures/kv-runtime/include -Ithird_party/upstream/engine/src/poly \
  -Ithird_party/upstream/engine/include -Ithird_party/upstream/engine/include/strata/hip_compat \
  -isystem /opt/rocm/core-10.2/include -c features/hachiware/private/qwen35_capture_observer.cpp \
  -o /tmp/herd-hachi-capture-observer.o
g++ -std=c++17 -O2 -Wall -Wextra -Werror -pedantic -fsanitize=undefined -fno-sanitize-recover=all \
  -Ifeatures/hachiware/include -Ifeatures/kv-runtime/include features/hachiware/src/reference.cpp \
  features/hachiware/tests/native_observer_boundary_test.cpp -pthread -o /tmp/herd-hachi-observer-boundary
/tmp/herd-hachi-observer-boundary
```

## Standalone fixed-input replay

`hachi_capture_replay_main.cpp` links only standalone HachiWare and the
pinned upstream engine with Dobby. The private target must be included
only behind a default-off root guard, after upstream targets exist:

```cmake
option(HERD_BUILD_HACHI_CAPTURE_REPLAY "Private HachiWare native replay" OFF)
if(HERD_BUILD_HACHI_CAPTURE_REPLAY)
    if(NOT TARGET strata-poly OR NOT STRATA_ENABLE_HIP)
        message(FATAL_ERROR "Private HachiWare replay needs the HIP Poly engine")
    endif()
    add_subdirectory(features/hachiware/private)
endif()
```

The target is also `EXCLUDE_FROM_ALL`. It is intentionally restricted to
GNU's x86-64 Linux nonvirtual member-pointer ABI and 16 single-NOP patch
entries. Resolve both actual addresses, reject duplicates/aliases or
nonzero adjustment/virtual tag, then verify that all 16 bytes at each
entry are untouched before installing either hook. If Dobby reports an
invalid/partial installation, terminate the private process immediately.
Do not link any other observer or module registrar into this image.

`--preflight` verifies both actual entries without a model, GPU access,
file outputs, or patching. Actual replay only accepts the two exact
canonical CSV artifacts from the existing **exposed** staged fixture
`research/attention-reference/fixtures/sage-p1-staged.json`. SHA-256
pins are compiled in for 58 prompt/32 forced IDs; canonical encoding is
comma-separated integers plus one newline. The driver only accepts a
single `STRATA_GPU_EXPERTS` pin, rejects other ambient `STRATA_*` or
`HERD_*` settings, and refuses to overwrite an output. The 57+1+32
schedule emits 34 capture receipts and 33 finite full-vocabulary output
rows (32,778,240 bytes), final position 90, with no bank creation.

`check_replay.py` separately verifies the actual process exit, frozen
input/done markers, all capture positions and layer masks, stable
recorded RoPE parameters, one actual pinned expert fingerprint, and
finite/complete output bytes and digest. Supply the native control
output and its independently verified expert fingerprint to check exact
byte equality; omitting them does not establish matched control parity.
Always retain independent receipt evidence that a comparison control
ran the same fixed IDs, options, model, schedule, and image lineage.
The parser's synthetic tests do not assert a successful GPU run.

### Optional committed-row semantic check (new source only)

A future build can pass `--check-rope` as its first replay argument,
then validate the new receipt with `check_replay.py --require-rope-check`.
Neither is part of the earlier immutable private binary. The optional
branch executes only after the capture bridge has committed the fixed
fixture. It reads position 89 from all ten layers and checks both heads;
it cannot examine pending data. The default replay does not take this
branch, and the previous logits-only artifacts cannot support this
semantic check offline.

For pinned ordinary Qwen35 attention, `attn_store` invokes the non-YaRN
kernel with a null frequency tensor, and the admitted image-free,
unrecorded text path has no axes or dynamic-position pointer. For
`j=0`, the angle's scale exponent is zero, so the independently derived
rotation angle is the actual text turn, required to equal the nonzero
absolute position. The helper takes the actual native rotation width,
checks components `0` and `n_rot/2` against a direct double-precision
sine/cosine rotation of the captured pre-RoPE pair, and requires all
channels at and beyond `n_rot` to match bitwise. This checks orientation
and the expected turn, not just length preservation.

The new diagnostic pair tolerance is fixed at
`2e-6 * max(1, |pre[0]|, |pre[n_rot/2]|)`. The relative factor accounts
for multiplication/FP32 rounding scaling with the inputs; the floor
avoids an impractically vanishing absolute tolerance for small pairs.
This is not a model quality gate or a direct proof of all vendor
transcendental error. At least one pair must have a predicted displacement
more than 16 times its tolerance, so an unrotated zero/near-invariant
capture cannot qualify. Missing untouched tail, mismatched turn,
position zero, or axes/frequency/YaRN/recorded shape is unsupported and
fails closed; this is distinct from actual tail or orientation mismatch.
No other rotated components, whole-model quality or GPU behavior are
claimed by the offline test.

### Matched native control, staged only

For the 58+32 staged observer, the control is an isolated relink of the
existing native-only main (features/kv-runtime/p1-trace/native_long_main.cpp).
It replaces the observer entry point and removes every Hachi/Dobby object.
All retained native objects/archives are checked by SHA-256 against the
observer link record. The vanished temporary spill object has an exact-byte
substitute in the original native build (not the turbo-instrumented
version). The original candidate and its results remain immutable.

Use the same externally verified GGUF, effective device/runtime and expert
pin as the observer. The staged plan uses the very same fixed input files
and hashes; the native driver uses context 128 with grow enabled, native
Q8, single sequence, 128-row prefill cap, no ring/graph/draft, and the same
remaining options. The actual plan must produce one native 57-row no-logit
call, one one-row final prompt call and 32 one-row forced calls. The
observer's fences/host read-only capture are intentionally absent in this
control. Do not use the 8K BFLA native run as a 128-context control.

After the independently approved control runs, verify_native_pair.py
checks both receipts, both measured raw input hashes (and native LE32
hashes), actual expert fingerprints, exit status, Hachi committed-row
semantic receipt, finite full raw rows, and exact byte equality. Supply
the model digests only from independently verified execution identity;
the checker is not itself a model pin or proof of the caller's receipt
custody. No real control was started while staging this candidate.
