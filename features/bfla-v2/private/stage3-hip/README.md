# Isolated BFLA Stage 3 full-support HIP witness

Opt-in **synthetic** witness; separate standalone CMake source tree,
excluded from ALL, not registered as a root target or CTest. This
does not install hooks, alter real Stage 1 replay, schedule a GPU run,
or admit sparse execution. It privately reads device allocations
with native Sage resident Q8 shape, using supplied explicit spans.

* Bounds: 16 Q heads, two physical KV heads, D256. One block per Q
  head, 256 threads; head 0–7 maps to KV head 0, 8–15 to KV head 1.
  Read scales from [row][2][8] FP16 and codes from [row][2][256]
  signed Q8. Decode to code×scale once per use; reject reserved
  -128, negative/non-finite scale and non-finite Q/accumulator.
* Every device block independently verifies each occupancy entry
  against the full absolute prefix [0,q+1), in exact block order,
  before using it. A future or padded row can never enter a valid
  span. Equal combined row counts cannot excuse a gap or reorder.
  Host also checks declared counts, capacities and mutable-range
  aliasing. Caller must prove actual allocations and stream ownership.
* Running max/mass/value (FP64) has no score or decoded-K/V materialization
  proportional to context: one 4,096-float tentative output plus one
  32-bit invalid flag, and per-CTA 256 doubles shared scratch. Supplied
  occupancy, operands, and allocator metadata are excluded. It is a
  slow correctness reference; no performance or capacity claim.
* Fences all tentative writes and reads device validation status before
  copying tentative output to the caller's device address. A known
  validation rejection leaves output intact even when another head
  succeeded. HIP API/device failure is surfaced separately, is not
  rollback, and warrants private teardown. This serialized API is not
  valid with graphs/default stream or concurrent mutation.

The payload test compares local pre-gate outputs against the bounded
CPU oracle on the **same** known native Q8 codes/scales, with nonzero Q
and values, different physical-head sign and outputs. It checks tail
clipping (poisoned future ignored, visible poison rejects), malformed
ordered spans, sparse-by-omission, short planes, output alias, late
head failure, nonfinite Q, and unchanged output for rejection.

Build, without launching the executable:

```sh
cmake -S features/bfla-v2/private/stage3-hip -B /tmp/herd-stage3-hip \
  -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_COMPILER=/opt/rocm/core-10.2/lib/llvm/bin/clang++ \
  -DCMAKE_HIP_ARCHITECTURES=gfx1030 -DCMAKE_PREFIX_PATH=/opt/rocm/core-10.2
cmake --build /tmp/herd-stage3-hip --target herd-bfla-stage3-q8-hip-witness -j1
```

A successful build is not synthetic execution, and an eventual
synthetic PASS is not native-engine parity. A later private native
probe must witness fixed post-RoPE Q and exact resident Q8 bytes
before gating, use matching route/rounding, compare all valid heads
and rows, and leave the native model output unchanged.
