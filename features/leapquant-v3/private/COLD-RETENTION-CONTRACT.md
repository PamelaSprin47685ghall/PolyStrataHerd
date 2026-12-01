# Bounded cold checkpoint retention, not active compression

Retain one eligible inactive layer-0 checkpoint instead of its dense
recurrent pair; reconstruct a fresh stock-compatible contiguous pair
before resuming. The rest of the engine state, other 29 GDN layers,
attention KV, and allocator lifetime must be qualified separately.
The private active p19 proof deliberately stays native-dense.

## Frozen format and byte claim

The proposed first policy is exact model and recorded accepted p19
anchor, window **2**, rank **2**, row smoothing on, **empty journal**,
eligible completed boundaries 19, 21, …, 127 under cap-128. No new
snapshot or batched/speculative cursor while an archive is being sealed
or restored. Partial windows are not serialized or rounded up; use the
existing dense checkpoint/fallback choice before admission instead.

The state gate does not parse bytes. The separate `cold_archive.hpp`
implements this deterministic fixed-size little-endian layout:

| Byte range | Data |
|---|---|
| 0–7 | exact 8-byte magic LQRETv1 plus NUL |
| 8–47 | ten u32: version, header bytes, layer, heads, key dimension, value dimension, past rows, window, rank, smoothing flags |
| 48–95 | six u64: generation, run, accepted position, total payload bytes, past bytes, encoded matrix bytes |
| 96–223 | four 32-byte pins: approved model, exact payload SHA-256, accepted source receipt SHA-256, committed-input trajectory SHA-256 |
| 224–255 | reserved, all zero |
| 256 onward | exact little-endian F32 B.past, channel-major three causal inputs |
| following B.past | 32 ascending head records, each F64 global scale, 128 F64 row scales, two 128-value F64 left factors, two 128-value F64 right factors, 16,384 signed byte row-major residual codes |

The canonical per-head matrix dimensions stay 128×128. Unused factor
slots are zero in a degenerate fit; finite positive scales, finite
components, and codes other than -128 are required. Decode in specified
order, require representable finite F32, reconstruct native columns,
and verify exact causal B.past against old accepted authority. Reject
unknown headers, nonzero reserved bytes or extra data. A self-hash does
not prove origin; the supervisor checks the external archive/trajectory
pin and qualified native owner too.

256 header + 98,304 exact past + 688,384 codec = **786,944 bytes**,
vs **2,195,456 bytes** for that dense layer pair, 1,408,512 fewer
serialized bytes (about 64%). This is not measured allocator savings
or total engine compression. A replacing CPU copy may briefly
hold both archives; an actual worker must budget encode/decode scratch,
FDs, device allocations and old references separately. At most one
cold archive generation is retained per owner at steady state:
if an old archive reader still holds it after restoration, refuse a
second archive rather than silently growing retention. Resuming that
generation can temporarily require both archive and fresh dense
storage, and no savings is credited during the overlap.

## Exact lifecycle

1. An exclusive supervisor admits accepted frontier/generation and
   valid empty window, refuses unowned routes, and snapshots the
   completed pair while native writes are blocked. Verify the archive
   decoder, exact B.past and the complete frame from distinct immutable
   data; external loader receipt, flush/fsync and actual publication
   are separate. Gate then seals a copied immutable artifact and
   refuses new dense loans.
2. Existing readers may outlast sealing. Their exact generation and
   loan serial must each be retired after the actual last-use event.
   Only then does the gate allow dense allocator release. Claim cold
   retention only after independent release completion; on uncertain
   retirement, fail closed without exposing/recycling either backing
   as successful. Before that point the dense original must remain
   authoritative and unmodified.
3. Restore into disjoint fresh contiguous stock-compatible backing with
   a new generation, at the same accepted frontier and approved owner.
   No reader resolves the candidate until the real decode/import fence
   receipts, exact B.past and reconstructed B.s checks pass and the
   new canonical state is published. Old archive loans keep old bytes;
   old dense tokens do not authorize new-generation work.
4. A completed next boundary may advance only exactly two rows with
   a new retired recording and no borrowed mutable dense state.
   No unknown state can be advanced, released, restored or reused.

`cold_retention_gate.hpp` is a serialized CPU ownership/state model
for those transitions, not the archive encoding, verifier, allocator
or runtime route. Its focused CPU/UBSan fixture checks two dense loans
blocking eviction, source immutability, generation rollover and next
boundary, old cold snapshots bounding retained bytes, and refusal on
unknown reader or release.

The fixed actual p19 CPU/UBSan fixture
`cold_archive_fixture_main.cpp` wrote, fsynced, reopened and decoded the
786,944-byte file (SHA-256
`80f08209d647a5a8c5fe6cc50220a8d897c3e68d76b9f2cb9d0f761bbbce02ee`).
The frame contains only rank-two factors, scale terms, residual codes
and exact B.past, not a dense replacement matrix. The reconstructed
native order was byte-identical to the previously pinned codec decode,
and independently accepted exact B.past matched. All eight malformed
cases failed even when synthetically re-pinned, including invalid
magic/byte order, stale generation, wrong B.past, reserved header data,
truncation, a nonfinite scale and a -128 residual code. No old GPU or
two-window error case ran again.

`cold_archive_owner.hpp` integrates that same sealed frame with a
real CPU backing owner. The focused fixture keeps an actual old dense
reader alive and eviction is refused, then retires it and resets
the last shared owner: the weak owner expires synchronously and the
2,195,456-byte dense payload is destroyed. While cold only the
786,944-byte immutable archive payload remains owned. A stale
generation is refused before decode/allocation. A new generation
consumes the archive once and restores fresh owned bytes with
identical prior exact-past and codec-matrix pins, while an old
archive reader still sees its unchanged original generation.
No re-encoding, GPU, model or drift replay was needed.

The owning-fixture evidence concerns actual C++ object and backing
lifetimes, not measured process RSS, kernel reclamation, or GPU
resident memory. Bringing this policy to a real inactive stock session
still requires a qualified device/allocator release and import
adapter plus native owner and full checkpoint geometry.

`cold_archive_device_main.cpp` stages the smallest separate
device allocator fixture: no model or layer kernel. It borrows
the original contiguous p19 allocation for one actual D2H read,
must refuse release while that reader's real event remains
unacknowledged, and retires/qualifies the exact read before a
successful hipFree. It then drops dense staging, retains only the
sealed archive payload for the cold phase, refuses stale generation
before allocating, and imports one newer generation from the same
archive into a fresh contiguous allocation checked by HIP. A
poisoned destination and separately retired readback check actual
import bytes. The old archive remains immutable. Raw pointer
address reuse after bona fide free is allowed; generation, release
and new allocation evidence form the authority. Compiler and link
passed under the independently pinned HIP runtime. Image SHA-256
`47424ed0287ed238e9bccde084ef5c04e34a97a36376fb28c15833052bdff859`.
One guarded run on PCI 0000:07:00.0 at 2026-12-01 00:35:36 UTC
recorded zero exit, empty stderr, and the exact three-event
terminal receipt. Before launch, the real device/lock and
101,986,304 B of VRAM in use were checked. The old readback retired
before hipFree, stale generation refused without allocation, and
the new import read back exactly while the held archive stayed
unchanged. The separately captured manifest SHA-256 is
`41e2ecb7e9e1bf65b793ff2acb90960c650d4c838f72d95baea16b23284e2862`.
No model or GDN executed. This demonstrates one allocator-owned
lifecycle, not driver VRAM-cache or whole-model resident memory
savings, or integration with a native engine owner.
