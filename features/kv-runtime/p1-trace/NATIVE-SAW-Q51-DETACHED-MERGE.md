# Private q51 detached two-frontier device receiver

`merge_q51_detached` accepts the receiver's externally serialized, live
arena/stream borrow and exact committed epoch. It revalidates the seven
canonical tiles against the allocation, scans 52 rows once, and materializes
both [0,48) and [0,52) from the same q51 Q15 into workspace-owned output
regions. The early checkpoint only normalizes; when valid, it does not
mutate the accumulator. A failure is sticky across the remaining tile.
The [0,48) result is an artificial crop, not position 47's native output.

Both host outputs are staged until the enclosing stream succeeds and both
summary checkpoints show exact frontier, finite normalization and a clean
error bit. A failure leaves the caller's previous output untouched; uncertain
retirement terminates the private process without destructing possible DMA
destinations. The receiver cannot grant ownership, attest producer-to-packed
lineage, advance the committed frontier, publish to the live engine route or
qualify performance. The private driver still has to enforce physical GPU
identity, external process/input/artifact identity and source-row provenance.

The GPU arithmetic is shared with the existing synthetic witness through
`native_saw_device_merge_kernel.hpp`; no archived device image or receipt
was rewritten. Only the focused ROCm gfx1030 receiver and synthetic witness
translation units were qualified at this step. Neither was launched.

## Private combined observation driver

`stage_q51_lineage.py ARCHIVED_Q51_MAIN FRESH_TU` requires the
independently pinned archived q51 driver source and exactly one occurrence of
each transformation anchor. It stages a fresh translation unit exclusively
and enables lineage only in the observer arm. The original native route and
its 33 output rows are unchanged. After exact accepted endpoint, stream
drain, successful native logits flush/sync/close and the unchanged typed
binding check, the observer creates `FRESH_LOGITS.q51.bin` exclusively.
It checks finite float planes, explicitly serializes floats in LE order and
requires successful sync/close before reporting `SAW_Q51_LINEAGE_V1 bytes=130784`.
On failure no independently trusted successful-process receipt exists;
a partial fresh sidecar may remain and must not be treated as evidence.

The sidecar is exactly 130,784 bytes with no header or padding. Order:
Q15 f32[256]; source K/V f32[52,256] each; K codes/scales and V codes/scales
in row order at 128/8/256/16 B per row; detached [0,48) and [0,52)
f32[256] each. Packed scales preserve the device bytes; float fields are
explicitly LE. The external runner binds the sidecar and actual success to
this source/image, accepted epoch, observed identity and original logits.
The generated TU passed GCC warnings-as-errors syntax check against the
current bridge and archived native include set; no link or execution was
part of this stage.

The separate combined image was statically linked from the pinned q51
recipe, replacing only its main and bridge objects and adding the
gfx1030 receiver object. Image SHA-256:
`fd0126aaf1e31d6a3defad042cd7d59dd0832bfd8db4da8a904746a29874a46d`.
Before/after input manifest checks, x86-64 PIE shape, the interpreter and
ordered dynamic dependency tags, existing native route symbols, and new
receiver symbol all matched their static obligations. Dynamic loader
behavior is not established by those tags. The image has not been
executed. A later admitted run needs only the new observer arm; reusing
the archived equivalent native route is a cross-image control, not a
new same-image control. Require exact anchored model identity, actual
process success, stable output/sidecar bytes and the independent offline
checker before attaching any evidence claim.

## Observed combined actual q51 result

Exactly one fresh observer arm was admitted 2026-11-30 23:58:43 UTC on
PCI 0000:07:00.0, with 101,986,304 B VRAM used before launch. It held
the private GPU lock, used the original 20+32/cap128/9500 profile and
reused the previously streamed full model SHA only with unchanged
device/inode/size/ns-mtime/ns-ctime and matching opened descriptor.
No control process or whole-file model hash was repeated.

The accepted typed q51 record (seven canonical slices, revision 34,
endpoint 52, exact Q15) and all 34 spans / 340 layer records matched
the archive. The 33 native-logit rows (32,778,240 B) were byte-identical
to the independently pinned **cross-image** native control:
`73f317922b073cb478d77ecb902b1fa46365da2febce05fc02df2a8fb863b156`.
The supervisor opened the fresh observer-only 130,784 B sidecar after
successful child exit, checked stable file identity and sealed SHA-256
`bb7b5202a0664707d2c7c26b36f17608b6b61132818cffbad04efcc028f06730`.
The independently reconstructed packing matched all 52 source rows
on all four planes. Device vs independent same-packed FP64 host
maximum absolute difference was 2.3471307564e-7 for 48 rows and
2.2596549609e-7 for 52 rows, with zero out-of-bound coordinates.
Observer, lineage checker, and wrapper all exited zero. Terminal
artifact-manifest SHA-256:
`f7b0754041513113c756121442bd4d8f1450a2d6145de8f54626f8fb4eba1114`.

This attests a short real-model one-head standalone shadow merge and
source packing, not replacement, live publication, arbitrary geometry,
a new same-image native control, or formal performance acceptance.
