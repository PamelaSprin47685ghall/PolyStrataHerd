# Private native q51 geometry and provenance adapter

`NativeSawQ51Bridge` is an uninstalled, CPU-compiled opt-in source adapter
for a fresh copy of the existing private observer driver. It does not modify
the archived observer/glue source, product, upstream, or its existing
20-prompt/32-forced fixture. The cap, expert schedule and ordinary route
remain 128/9500/original Q8 native. No native destination is replaced.

In the pinned Qwen35 ordinary `attn`, query projection and
`head_norm_rope` run before `attn_store`; the original attention output and
gate have not run when that store returns to the wrapper. The adapter
requires the exact active engine, block, layer, sequence, stream, absolute
position and shape, and calls the original store once. It checks the
extent/disjointness of the entire live Q range against all writable shadow
backing before the unchanged verified encoder. It snapshots the last
forced q51's flattened query head 15 (associated physical K/V head 1)
on the exact native owning stream at that boundary. An independent fresh
event is recorded after the copy; both event and stream completion are
required, and a nonfinite or incompletely copied Q is refused. The pinned
source places q51 at ordinary position 51 (`q.turn(51)==51` check; image,
recording and alternate routes already excluded).

Native K and V originate from the checked same-stream view for each actual
store; the unchanged encoder writes only the private arena, verifies both
heads' encodes and Q8 V completion, and the actual capture ledger requires
all ten layers in order for every lease. No fabricated per-head reports
are passed into the separate resident gate. Only after actual endpoint
completion and the capture ledger's commit at 52 can the adapter produce
seven canonical, committed-only descriptors, mapping physical head 1 with
no row beyond q51. It uses the exact layout passed to the original encoder
and the new arithmetic-free canonical visitor. The receipt includes a
snapshot of 256 query f32 and descriptors as immutable host values, not a
borrow, persistent ownership proof or claim that a device merge ran.

## Adoption into a separate executable

Use a fresh private driver derived from the separately pinned, known
`native_saw_observer_main.cpp`: keep its same-model-descriptor/admission,
exclusive Dobby targets, direct independent hipMalloc arena/staging/flags,
single active wrapping owner, native-only control, and actual full original
logits checks unchanged. Replace only its wrapping observer type in the
opt-in image with `NativeSawQ51Bridge`, add this translation unit to the
original separately pinned observer/link inputs, and require a q51 receipt
after 33 original output rows and the final exact frontier. The old
observer glue remains linked for the unchanged profile verification.
Bind writes/readbacks to driver-owned real nonalias allocations, not merely
arbitrary external virtual addresses, and retain backing until the final
fence. The wrapper is not a general-purpose allocator, VMM alias detector
or registrar; unknown retirement requires the same terminal private
process isolation as the current driver (no unwinding those resources).
Current archive images, fixture and receipts are untouched. If adding a
new stdout marker, use a versioned checker/sidecar and do not reinterpret
V1 archival receipts. Require matched original output independently.
A real read-only q51 all-device merge and detached consumer lifetime would
still require a separate receiver and independent ordinal/PCI/run admission.

CPU syntax qualification (no hip init or model load):
```sh
R=/opt/rocm/core-10.2; U=third_party/upstream/engine
g++ -std=c++20 -DSTRATA_USE_HIP=1 -D__HIP_PLATFORM_AMD__ \
  -fno-access-control -Wall -Wextra -Werror -fsyntax-only \
  -Ifeatures/kv-runtime/include -Ifeatures/saw-int4/include \
  -I"$U/include" -I"$U/src/poly" -isystem "$R/include" \
  features/kv-runtime/p1-trace/native_saw_q51_bridge.cpp
```

No adapter link, native replay, loader attestation, GPU, numerical
acceptance, long-cap lift, serving change or performance claim here.

## What a single q51 value cannot prove

The typed q51 receipt independently checks geometry and carries Q bytes,
not per-row packed K/V content attestations. The pinned encoder's source
and destination stride and absolute-row offset can be checked statically
(`hipMemcpy2DAsync` for K and the pre-offset native `store_q8` for V).
For a producer span starting at p, the K gather reads logical row i at
float offset 512i + 256h and packs into head h at row p+i. The V wrapper
passes pos=0 to native `store_q8` with destinations already offset to
head 0 of row p. In the native kernel `row=gb/16` and `blk=gb%16`;
for this 512-channel row it advances by 512 code bytes and 16 half
scales. Head h starts 256 code bytes and eight half scales into that
same row. Those are the same absolute slots as the layout's V descriptors.
This addresses the producer's indexing on pinned source; it does not
bind the content of those slots in an independent runtime receipt.
That code-level evidence is distinct from runtime proof of per-row bytes.
Even a later correct q51 shadow value does not independently prove row
order: jointly swapping already-positioned K and paired V rows within
its visible prefix preserves the mathematical mix when no additional
position-dependent scoring is applied. For two rows with score weights
1 and 3 and values 2 and 10, either full order gives 8, but the first-row
cutoff gives 2 versus 10 under a swap. This is a counterexample to using
single-frontier equality as a row-order test, not a finding of a swap.

Preserve the existing typed receipt and exact original-output comparison.
If a future reader's mapping remains unresolved after inspecting its
source and available bytes, use an independent source-indexed content
binding or the smallest synthetic two-frontier check before any model
replay. Device mapping still needs its own evidence; a toy alone doesn't
qualify the real backend.
