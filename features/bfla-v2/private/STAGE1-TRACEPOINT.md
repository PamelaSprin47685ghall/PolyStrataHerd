# Private pinned Qwen35 BFLA Stage 1 tracepoint

The separate CPU shadow and Qwen35 tracepoint translation unit implement
the first attachment slice of the BFLA prefill plan as an injectable
adapter. An isolated target now owns registration and replay, as documented
below. No native dispatch, GPU copy, sparse read or model accuracy has been
measured.

The isolated driver must preflight all active hook addresses before
any installation, supply exactly one original `Qwen35::attn` trampoline and
one original `Qwen35::attn_store` trampoline, and forward intercepted calls
to `Qwen35Tracepoint::attend/store`. Neither trampoline may point back to
an installed replacement. The caller owns one session and keeps the
engine and actual device context alive until its destruction. It must
route every engine eval through `Qwen35Tracepoint::eval` with explicit
`Phase::prompt` or `Phase::forced`, including the final prompt singleton,
provide the prior checked file-backed ID schedule, and verify the upstream
expert-placement fingerprint independently of the local observed count.
No other feature owner (including P1 SAW or Turbo) can patch the same
target in this initial driver.

The observer leaves native attention and all decode outputs on their
original route. On each prompt store, it invokes the original once, copies
the post-RoPE FP32 `k_` plane on the original HIP stream into a bounded
pinned buffer before scratch reuse, then indexes completed 128-row
blocks with the CPU Stage 1 equations. Its open-block scratch is at
most 127 unpooled 32-wide features per layer. It exposes indexed full
blocks as snapshots, never open blocks. These captures are deliberately
synchronous for correctness, not a performance path. Forced evals
exercise exactly one native store per layer and produce no new index
blocks. All layers and relative ordering are checked. A completed eval
receipt is emitted only after observing exact engine position and the
explicit stream fence. Shape/lifecycle/layout/copy errors are fatal to
the session and cause no fallback, no further publication, and no
rollback claim.

Standalone CPU fake-native regression proves both native call accounting
and partition-invariance at a complete block boundary:

```sh
c++ -std=c++17 -O2 -DNDEBUG -Wall -Wextra -Werror -pedantic \
  -fsanitize=undefined -fno-sanitize-recover=all \
  -Ifeatures/bfla-v2/include features/bfla-v2/tests/stage1_native_shadow_test.cpp \
  -o /tmp/herd-bfla-stage1-shadow-test
/tmp/herd-bfla-stage1-shadow-test
```

It covers prompt-singleton vs forced mode, all ten ordered native layers,
one-shot vs split append and direct pooled CPU-reference agreement,
wrong phase, missing/duplicate store, failed capture/fence, unmatched
engine position, and post-failure index/replay rejection. The actual
tracepoint was compiled with the pinned private `trace.cpp` build flags,
including `-fno-access-control`. Integration still needs actual device replay and before/after output parity. Stage 2/3 and all performance claims are
outside this adapter.

## Standalone replay target

Configure the root with `-DSTRATA_ENABLE_HIP=ON -DHERD_ATTACH_SEAMS=OFF
-DHERD_BUILD_BFLA_STAGE1_REPLAY=ON` and the usual pinned HIP, gfx1030 and
Dobby configuration, then explicitly build `herd-bfla-stage1-replay`.
The option is default-off and the executable is excluded from ALL.
It carries no pre-existing module registrar, owner, main, or serving code.
Only the two distinct, nonvirtual and unadjusted native member addresses
are admitted before invoking Dobby, and a partial installation terminates
the isolated process before any replay. Neither installed hook calls an
unvalidated trampoline. Process teardown, not unhooking, is the lifecycle.

Replay requires canonical checked CSV token files and exact artifact hashes
for 8,160 prompt IDs and 32 forced IDs. Only `STRATA_GPU_EXPERTS` may be set
among STRATA_/HERD_ overrides. The last prompt ID is evaluated separately
but remains a prompt; forced evaluation cannot update the prefix index.
The process writes 33 finite full-vocabulary rows to a fresh output path.
`BFLA_STAGE1_DONE` and exit zero are both required: an output file without
them is invalid. Receipt verification still must independently confirm
the upstream observed expert fingerprint, all ten layers, and raw logits
parity to a native 8K reference. No device execution or performance is
implied by building the executable.

## Strict producer receipts for future runs

The default-off replay now prints both raw SHA-256 and unsigned LE32
SHA-256 from the actual checked prompt/forced artifacts. It feeds those
same parsed vectors to the observer without reopening token paths. After
engine open, hook installation, and observer runtime admission, but
before any eval, it also emits a single typed `BFLA_STAGE1_READY` line.
Context, max rows, window, vocabulary, cache count, and native KV format
are read from the loaded engine; graph/draft flags, resident and grow state
are read from loaded options (draft activity is checked as well). The
existing tracepoint enforces its stricter stream, geometry and native
profile constraints; the emitted subset is not a replacement for that
runtime check or for the expert fingerprint and ordered-layer receipts.

This protocol is compatible with the separate offline
`bfla_stage1_pair.py` strict checker. Current changes are source/host
protocol evidence only. They do not modify existing legacy receipts,
qualify a new GPU image, establish any Stage 2/3 claims, or warrant a
replay solely to improve old metadata.

The added host-only helper can be compiled independently:

```sh
c++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -pedantic \
  -Ifeatures/kv-runtime/p1-trace \
  features/bfla-v2/private/stage1_replay_protocol_test.cpp \
  -o /tmp/herd-bfla-stage1-replay-protocol-test
# Args: prompt.csv exact-prompt-raw-SHA256 forced.csv exact-forced-raw-SHA256
```

The helper does no engine work. It exercises the production formatter
and real token read/parser on caller-provided artifacts. The host check
fed generated canonical files into the actual helper, then combined its
two output lines with independent synthetic span/completion records and
validated them with the strict checker (970 markers). A wrong forced-file
hash produced a nonzero return and no protocol stdout.
