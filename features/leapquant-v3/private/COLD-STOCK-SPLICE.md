# Why a stock cold-checkpoint splice needs a typed owner

This is static inspection and a default-off private manifest
admission model. No upstream edit, allocator redirect or runtime
activation was made.

## Existing seams and exclusions

- `stable-checkpoint` redirects the array allocation/deallocation
  in the upstream `spill.cpp` TU. It pools bytes of any eligible
  size and does not identify model, trajectory, layer, accepted
  position or state-vs-KV purpose. Feeding it compressed bytes
  would silently break consumers expecting the original length.
  Pool release also need not free the dense mapping.
- `Conversations::Checkpoint` and `Rows` share `Spill` pointers
  behind different semantics. `branch` and `from_pinned` may
  share a checkpoint with another current or pinned slot.
  `Conversations::release` traverses noncurrent slots and skips
  resident-pinned blobs, but does not prove a particular shared
  checkpoint has no active aliases. `Spill::data/release/write`
  use raw original-width bytes and an asynchronous writer.
  A successful call to release is neither a typed inactive owner
  receipt nor completed allocator retirement.
- The nearest meaningful boundary is a **fully accepted native mark
  in an explicitly inactive parked slot**, after the containing
  request leaves, with the exact KV rows still independently
  associated and all alias/writer/readers accounted for. A pending
  `inside` mark is not accepted until `read`; `rewind` discards
  it. Stock `park` may decline the request entirely. Its default
  1,024-token minimum does not even reach the proven cap-128
  windows. Do not use a synthetic stock default claim here.
- `state_at`, `Conversations::save/restore`, and
  `Engine::load_state` require the full native exact-length blob.
  `Engine::save_state` obtains all layers from pinned backing,
  and some `read` paths use the per-layer copy without that
  method. Do not splice inside an opaque file schema or intercept
  one save/load function as though that covers every checkpoint.

## Minimum explicit private manifest

For the independently verified single-card/no-draft Sage geometry
only, `Engine::alloc` gives one recurrent slab, and layer 0 lies
at byte zero. With 30 exact 2,195,456-byte GDN pairs and no extra
state, the required dense snapshot shape is 65,863,680 bytes.
An external supervisor must independently attest that exact
geometry and ownership for the **actual** snapshot. Preserve the
remaining 63,668,224 bytes byte-for-byte as opaque tail and keep
all KV bytes untouched. Do not infer narrower geometry just
because a size looks compatible.

`cold_stock_splice_plan.hpp` checks role, complete accepted identity,
sole inactive ownership, alias accounting, quiesced writer, known
offset/shape and separate pins for dense source, compact archive
and opaque tail. It is default-off and installs no route. A
possible full-state envelope (256-byte new metadata + 786,944-byte
proved inner archive + unchanged tail) would be 64,455,424 bytes,
saving 1,408,256 bytes, **about 2.14% of this full dense state**,
not 64% of the full checkpoint and not a GPU memory claim.

Before reverting to dense, explicitly establish the original
complete dense object is still available. If compact data was
already adopted and the original released, unsupported or damaged
restore rejects rather than claiming a fallback. Rebuild the whole
exact-length stock extent into a separately owned fresh generation
with unchanged opaque tail and validated codec-prefix bytes **before**
any native load; ordinary stock save/load/sequence readers must
never see a compact pointer. Do not accept active/shared/pinned
state, KV blobs, inside-due, disk, speculative, batch or split
routes for this pilot.

The missing upstream-facing capability is not a codec or allocator:
it is a typed checkpoint owner that exposes explicit inactive
publication, stock-layout/source identity, complete shared-read/
writer retirement, and verified fresh full-materialization before
load. The existing stock Spill/Conversations interface does not
provide that as an interposable seam. A future private driver can
own an alternate explicit checkpoint container beside untouched
Engine calls; using it in the current server would mean adapting
the owner/readers, not registering a generic allocator hook.
The manifest fixture test allocates no dense blob and does not
touch or recalculate prior actual checkpoints.

### Private full-state owner (compile gate only)

`cold_stock_splice_owner.hpp` implements a default-off, single-threaded
replacement for an explicitly authorized, independently attested inactive
checkpoint in a unique immutable full buffer. It verifies full-state,
prefix and tail SHA pins, the existing typed archive/source/trajectory
binding, and exact B.past; allocates isolated read-only archive and tail
copies before releasing the original. No alias or route inference.
The external source receipt must explicitly bind the approved prefix pin to
the approved archive and trajectory; the API does not create that receipt.
A newer generation can materialize a separate complete contiguous buffer
without mutating the archived bytes or touching stock. Unsupported or
unarmed capture leaves an available original untouched; unsupported restore
after eviction has no dense fallback. No disk envelope is implemented.
Transient copies raise peak host allocation and are not steady-state
footprint savings or a GPU residency claim.

Both function bodies were instantiated with C++20, O2 and
`-Wall -Wextra -Werror -c` only. There is no independently attested complete
native checkpoint for this boundary, so no full retained tail was invented,
no complete snapshot was replaced/materialized, and no GPU/model was run.
Runtime next gate: an explicit full inactive producer with quiescence and
alias evidence, full/prefix/tail pins, and externally witnessed decode
and fresh generation consumption. No allocator or stock hooks are installed.

Whole recurrent state only (excludes KV). For planning, **if** each additional
pair independently qualifies with the same 2,195,456 → 786,944 byte shape,
the serialized payload saving is at most `1,408,512*n - 256` bytes under
one shared 256-byte envelope before any additional index/authority overhead.
Even allowing 256 bytes of outer metadata per pair, threshold arithmetic is:

| Whole recurrent state saving target | Total independently qualified pairs |
| --- | ---: |
| 10% (first meaningful capacity gate) | 5 |
| 20% | 10 |
| 25% | 12 |
| 50% | 24 |

Only the layer-0 pair has physical archive evidence, not a complete retired
stock checkpoint, and nothing here extrapolates further pairs' fidelity,
runtime, or compressibility.

### Producer decision: standalone export is possible, stock retirement is blocked

There are two distinct capabilities:

1. A private, serialized single-card caller can verify a successful Engine
   read and its actual accepted endpoint, provide a unique full host
   destination, then call `Engine::save_state`. That routine synchronizes the
   engine stream before copying all retained recurrent bytes to the caller.
   This would produce an independently pinnable **exported copy**, not
   proof that any native parked checkpoint or pinned staging was retired.
   It needs a genuine runtime witness that does not presently exist here.
   `Conversations::save` can export the current end, or an existing mark,
   together with rows, but also leaves the slot and its owners intact.
2. No public `Conversations` operation exports and transfers a sole retired
   accepted mark together with a quiescence proof and its reentry contract.
   `inside` loans are preacceptance write addresses, `read` accepts rather
   than transfers ownership, `state_at` is private, and the public
   `release` reports neither identity nor exclusive retirement. The
   configurable `park_min` can be lowered from 1024 by a private caller,
   but cannot remove aliasing or manufacture a take/restore interface.
   Keeping the current default, the proved positions 19–127 do not park
   at all. For a stock benefit, cold integration therefore stops here.

A useful future owner interface must atomically offer only a retired,
accepted, typed recurrent mark (not KV) with exact model, endpoint,
sequence/generation and layout; seal writer/reader completeness and
exclude every active/pinned/branched alias before transfer. It must leave
the original untouched on a declined request. Reentry must lease a new
generation and require a complete contiguous restore before any native
slot, loader or computation sees it. Preflight a credible producer and
five independently qualifying layer pairs before paying for whole-state
cold work: one pair is only 2.14% of state, steady-state; 5 merely meets
a conditional 10% of recurrent state, not total process memory. Multiple
pairs repeat encoding/copies and increase cold reentry traffic; no
runtime or throughput conclusion follows from payload arithmetic.

If the next milestone is active instead, the first nonduplicative
experiment is one bounded private trajectory with **two** successive wide
enough checkpoint boundaries: p19→p20 codec commit, stock p20→p21,
then p21→p22 codec commit, all on the same untouched native state slab.
Exact same-partition stock control and a separate CPU oracle must freeze
each entering matrix/operands and expected composition before assessing
the second boundary; do not compare candidate p21/p22 to old p19 receipts
or drive the candidate with stock p21 projections. Require distinct import,
terminal and commit events at each row, per-row accepted position and
exact stock convolution history, cross-generation non-replay, and an
outer p22 readback before making a repeated canonical activation claim.
An exact p19 mechanism receipt already exists. Such a second-boundary
case would validate composition, not a speedup: the diagnostic wrapper
performs host readbacks and synchronizes on every armed boundary.
Any performance-facing active design must replace that diagnostic
transport with an independently bounded device-local one, and earns
no capacity credit while the stock slab is retained.

### Actual disk session seam, separately deferred

`poly/main.cpp::session_file` (SAVE/RESTORE) and
`save_pin_file`/`pin_session_named` use streaming callbacks around
`Conversations::save/restore/pin_named`. A versioned opt-in disk container
could transform qualifying recurrent mark records there, including the end
mark produced by `Engine::save_state` when not already saved, without
needing a parked owner. Restore would verify the entire external container
and archive provenance before any mutation, then present complete
stock-format dense marks to the existing restore path. This is not an
in-place file format change: `read_start` requires exact stock byte lengths
and the current top-level checksum is checked after stock restore has
begun mutating the engine. Preserve other marks, tokens, and KV verbatim;
legacy stock files stay stock. Exact p19/≤128 evidence must not authorize
arbitrary saved marks.

This option affects **disk bytes only**. It saves at most ~1.41 MB per
eligible mark (~2.14% of recurrent-only bytes, less including KV and
overhead), pays encode/decode and full dense rehydration, and leaves
steady host/VRAM unchanged. The repository's stable-checkpoint notes say
production does not enable disk sessions. Defer this integration until
there is an actual session workload and independently qualified multi-layer
benefit; do not confuse the already-integrated stable-checkpoint pooling
of native buffers with Leap compression or memory reduction.
