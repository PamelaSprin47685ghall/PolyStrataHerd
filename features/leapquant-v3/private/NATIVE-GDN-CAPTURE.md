# Private read-only Sage GDN pair tracepoint

This translation unit is a hook **target adapter**, not a registrar or an
entry point. Its consumer must provide the original pinned
`Qwen35::gdn(Qwen35::Block&, int)` trampoline, reserve the one native seam
exclusively and route each admitted `Engine::eval` through the wrapper.
It must not install or enable the distinct `gdn_block_pass` route.

The wrapper admits the single-sequence, unsplit, text-only, graph/draft/
speculation/ring-disabled, cap-128 Sage shape. A trial is one native eval.
It expects all 30 GDN calls in pinned layer order, calls the original
exactly once at each admitted callback, and selects exactly one layer.
At position zero it copies that actual initial state. At each selected
callback it enqueues one contiguous device-to-host copy **after** the
original function, on the same native stream. It uses the physical
`Qwen35::alloc_caches` layout: GDN ordinal `layer-layer/4`,
`B.past` at the start of that layer, `B.s` immediately after the three
convolution rows. The backing segment and both native pointers are checked.

Before publishing, the wrapper requires successful return from eval, exact
end position, complete callback coverage and a checked native-stream fence.
The host `NativePair` then validates both planes are finite and publishes
one immutable accepted snapshot. No engine state is written or restored.
A device or receipt failure invalidates this whole diagnostic; it does not
roll back engine state. Host pinned staging cannot be freed while an
outstanding failed transfer may still own it. The caller serializes access,
keeps the original stream alive through probe teardown, retains no usable
probe after failure, and restarts a fresh private engine when required.

CPU endpoint test (mock native calls, D2H enqueue and fence):

```sh
g++ -std=c++17 -Wall -Wextra -Werror -pedantic -O1 \
  -fsanitize=undefined -fno-sanitize-recover=all -Ifeatures/leapquant-v3/include \
  features/leapquant-v3/private/native_capture_endpoint_test.cpp \
  -o /tmp/leap-native-capture-test && /tmp/leap-native-capture-test
```

The pinned Qwen35/HIP translation unit can be compiled standalone:

```sh
E=third_party/upstream/engine
g++ -std=c++20 -Wall -Wextra -Werror -O1 -fno-access-control \
  -DSTRATA_USE_HIP=1 -D__HIP_PLATFORM_AMD__=1 \
  -I"$E/src/poly" -I"$E/include" -I"$E/include/strata/hip_compat" \
  -Ifeatures/leapquant-v3/include -isystem /opt/rocm/core-10.2/include \
  -include "$E/include/strata/hip_compat/cuda_runtime.h" \
  -c features/leapquant-v3/private/qwen35_gdn_pair_tracepoint.cpp -o /tmp/leap-trace.o
```

Both passed on jykj against the pinned engine checkout. This does not
establish actual GPU capture, successful trampoline installation, native
output parity, or an implemented LeapQuant replacement; those need a new
private registrar and a bounded explicitly admitted replay.

## Separate replay target

The subtree provides an `EXCLUDE_FROM_ALL` target; wire it only behind a
new default-off option at `features/CMakeLists.txt`:

```cmake
option(HERD_BUILD_LEAP_GDN_PAIR_REPLAY "Allow isolated Leap GDN pair observation" OFF)
if(HERD_BUILD_LEAP_GDN_PAIR_REPLAY)
    if(NOT STRATA_ENABLE_HIP OR NOT TARGET strata-poly OR NOT TARGET dobby_static)
        message(FATAL_ERROR "Leap GDN pair replay requires a private HIP build and Dobby")
    endif()
    add_subdirectory(leapquant-v3/private)
endif()
```

Build the explicit `herd-leap-gdn-pair-replay` target separately; it
does not use the product registrar, module objects, or server main.
The only direct Dobby target is the non-adjusted `Qwen35::gdn` method
in the pinned Linux x86-64 ABI. The preflight requires both distinct
target/replacement addresses and the untouched 16-byte single-NOP
entry. The caller must use only the intended private executable.

The private entry requires one declared ordinary Sage model, GDN layer ID,
independently pinned unsealed prompt/forced CSV inputs, and two distinct new
output paths. Prompt count is 2–96; forced count is exactly 32. No default
fixture or model is selected. Syntax for a later authorized offline run:

```sh
STRATA_GPU_EXPERTS=9500 ./herd-leap-gdn-pair-replay \
  --model EXPLICIT_MODEL --layer 0 --prompt UNSEALED_PROMPT --prompt-count N \
  --prompt-sha256 SHA --forced UNSEALED_FORCED --forced-sha256 SHA \
  --logits-out FRESH_LOGITS --state-out FRESH_STATE
```

The token parser checks the actual consumed files, not just paths.
The effective engine must qualify before copying. The model opens by
descriptor and is checked for stability; the CLI does not attest a model
content digest, so a later test must pin that independently if needed.
The output state is two contiguous little-endian float32 images (native
initial and final), each `[B.past][B.s]`; native logits are 33 complete
unchanged-size rows, whose equality to an unhooked control has **not** been
measured. Treat both files as incomplete without exit zero and the matching
`LEAP_PAIR_DONE` positions, sizes, and count. These outputs do not commit
an accepted quality result and are not power-loss durability guarantees.

The private CPU object relink uses the pinned padding-reviewed Qwen35 and
native upstream cached objects; `replay_preflight_test.sh` passed six
negative cases with no model open, hook installation or GPU. In the verified
relink the GDN entry disassembly shows sixteen one-byte NOPs. Native Dobby
installation and a positive GPU run remain to be verified.

## Offline receipt verification

`replay_receipt.py` is an engineering checker, not a profiler or quality
gate. Pass the independently pinned plan SHA-256 and the exact executable,
two token inputs, shell exit-status file, stdout, stderr, logits and state
files from one attempt. The checker expects the native expert count and FNV
in stderr, distinct ordered input/done receipts in stdout, the exact layer and
consumed token IDs, and zero exit. It checks the native Sage 128/16/32 GDN
geometry (24,576 convolution floats and 524,288 matrix floats per image).
Initial planes must be byte-zero, as expected from the pinned engine's
same-stream reset; final planes and all 33 full-vocabulary native rows must
be finite. All file lengths and per-plane SHA-256 values are computed from
the consumed bytes. Paths are not accepted as evidence of contents alone.

```sh
python3 features/leapquant-v3/private/replay_receipt.py \
  --plan PLAN --plan-sha256 INDEPENDENT_PLAN_PIN --exe EXE \
  --prompt PROMPT --forced FORCED --exit-file EXIT_RECEIPT \
  --stdout STDOUT --stderr STDERR --logits LOGITS --state STATE
```

This can reject wrong layer IDs in the receipt but raw state floats do not
include an independent layer tag. An equal-size finite file from another
layer may only be rejected if its bytes disagree with independently pinned
evidence (`--expected-state-sha256`). Likewise a native logits pin may be
checked with `--expected-logits-sha256`. A green receipt does not establish
native unhooked output equality, state replacement correctness or quality.
No full model is rehashed by the checker; model and actual launch provenance
are obligations of the trusted runner, not facts derived from a compatible
state shape. The CPU test in `replay_receipt_test.py` includes wrong layer,
truncated span, nonfinite value, cold state mutation, and same-shape finite
substitution with an explicit pin.

## Same-link-lineage short native comparator

Do not reuse a Hachi or 8K control solely because it has an equivalent model
or fixture. The focused reconstruction rebuilt the original immutable Leap
observer byte-for-byte (the original and rebuilt SHA-256 values match,
and a direct comparison matched). Its two freshly reconstructed upstream
objects and the same cached, pinned 17 other upstream objects were then
used in the same order for the native short control, along with the same
eight runtime library arguments. Only the driver objects and the observer's
Dobby dependency differ; the unhooked control has neither Dobby nor Herd
hook symbols. The immutable private lineage receipt lists and hashes all
inputs and saves the actual compile/link argv. Those are build facts, not
GPU-equivalence results.

The control is the existing native-only short driver under a new exact link,
with cap 128, resident Q8 (`kv_grow=true`, `kv_resident=0`), batch zero,
no draft/graph, window 1, prompt batch 128, VRAM reserve 1024 MiB, no CPU
expert share/swaps and the **same 9,500 expert placement and FNV**, not a
9,200-expert result. The admitted fixture replays the existing exposed
58+32 IDs as 57 prompt rows without logits, one prompt singleton with
logits, then 32 forced singleton rows. An independently approved isolated
runner must establish the same immutable model and environment for both
arms. For a future authorized GPU slot only (check exclusive idle status
separately), use the pinned executable and inputs:

```sh
# Run in a fresh native attempt directory; stdout/stderr/exit status are separate artifacts.
set +e
env -i PATH=/usr/bin:/bin HOME=PRIVATE_HOME ROCM_PATH=/opt/rocm/core-10.2 \
  LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib HIP_VISIBLE_DEVICES=0 STRATA_GPU_EXPERTS=9500 \
  timeout 300 NATIVE_EXE --model PINNED_MODEL --context 128 \
  --prompt PROMPT --prompt-count 58 --prompt-sha256 PROMPT_SHA \
  --forced FORCED --forced-sha256 FORCED_SHA --out NATIVE_LOGITS \
  >NATIVE_STDOUT 2>NATIVE_STDERR
printf '%s\n' "$?" >NATIVE_EXIT
```

Compare only after both attempts have committed their evidence:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 features/leapquant-v3/private/replay_control_compare.py \
  --plan CANDIDATE_PLAN --plan-sha256 CANDIDATE_PIN --exe CANDIDATE_EXE \
  --prompt PROMPT --forced FORCED --exit-file CANDIDATE_EXIT \
  --stdout CANDIDATE_STDOUT --stderr CANDIDATE_STDERR --logits CANDIDATE_LOGITS --state CANDIDATE_STATE \
  --lineage LINK_PROOF --lineage-sha256 LINK_PROOF_PIN --native-exe NATIVE_EXE \
  --native-exit-file NATIVE_EXIT --native-stdout NATIVE_STDOUT \
  --native-stderr NATIVE_STDERR --native-logits NATIVE_LOGITS
```

The offline comparator re-verifies the observer response, rejects any
observer activity in native logs, verifies typed ordered native input,
settings, phase and 34 eval receipts, and requires the agreed expert FNV.
Distinct regular-file blobs are compared row by row, with native finiteness
and consumed byte identity. Exit 0 means all 33 rows matched byte for byte;
1 means valid evidence with differing rows; 2 means invalid evidence.
It never treats successful comparison as a quality or state-restore result.
Only CPU ABI/linkage and synthetic receipt tests are covered here.
