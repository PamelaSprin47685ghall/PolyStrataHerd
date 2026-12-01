# SAW / KV-runtime: normal product integration decision

**No optional product owner is attached by this stage.** V2 and q128
are correctness receipts for a private shadow. The model-free NearFour
test failed the explicit speed decision (P640 218.0645 µs vs 46.319 µs,
0/6 favorable pairs); B=8 also remains deferred. Do not attach either
path, even disabled by default, merely to produce an ON seam count.

Three tempting alternatives do not ship the requested behavior:

* `kv-p1-trace` is a private CMake option wrapped around a fixed offline
  `main` and counts native/diagnostic calls. It does not supply normal
  product KV allocation, save/load, or an accepted read path.
* `herd_kv/archive_header.hpp` validates its own bounded DenseRows
  metadata only. It does not implement the native Saved payload,
  authenticate its producer or payload, or modify an actual sequence.
  Attaching it to native file I/O would reject good archives or call
  metadata success migration success.
* The proven source/attend seams require a fixed single-reservation
  diagnostic lane. Attaching them to live requests to observe every
  post-store operation would create overhead, race unsupported
  lifecycle changes and provide no cache-format or storage benefit.

## Blocking product dependency

The first non-performance reason to ship a real SAW/KV provider is
bounded native KV storage occupancy reduction without changing token
or archive ownership. A normal Qwen35 provider needs one contiguous
lifetime from owner selection before `Engine::open`, allocation by
`Qwen35::alloc_caches`, accepted writes/reads, binding or sequence
generation, to orderly release. The existing packer/layout/ledger are
reusable components, but do not establish that lifetime.

The normal route's paired transitions are visible in:

* `qwen35.cpp:187` allocation; `:824` original store; `:1225`
  attention; `:1269` block/guess path and `:1288` row-mapped dual
  admission. The single-token packed lease is not authority for all
  those producers.
* `engine.cpp:4249–4271` loads the card state/position separately
  from row payloads. `qwen35.cpp:489,632` saves and restores actual
  backing, and `:630` synchronizes ring state for restore. A saved
  position or token prefix alone cannot reconstitute the packed
  state and invalidate outstanding borrows.
* `engine.hpp:446–450,1085` shows actual bound sequence ownership;
  a numeric slot with a coincidentally equal position is not the
  same sequence generation.
* TurboQuant already replaces Qwen35 allocation, store, attention
  (including guesses and rows), row width, save, load and restore
  helpers in `features/turboquant-kv/src/seams.cpp:539–549`. It is
  another owner, not a transparent source of stock layout. A real
  new owner must refuse the conflict before patching/allocating or
  use an explicitly unified provider; stacking hook descriptors is
  not composable ownership.

A functional storage replacement cannot silently keep the old Q8
cache and count the G64 size reduction, nor reconstruct original
Q8 K bytes from lossy G64 to fall back after any accepted packed
append. Native fallback is possible only before selecting the
format for that sequence or with a formally separate migration/
restore contract. Merely checking the native projection ABI does
not resolve any of these constraints.

## Smallest acceptable reopen

Deliver a normal `strata-poly` optional per-sequence storage owner
admission plus one actual supported lifecycle transaction: native
allocation replaced (not duplicated), prefill/store and singleton
read, save/reload with authentic layout and generation, then one
further append, with unsupported route explicitly refused before
first write. Existing machinery may be reused, but not the
deferred packed reader until a substantively new read/readiness
shape qualifies. A shared seam must have one owner and no service
default change. A targeted same-image normal-path ON/OFF check
must assert installed seam counts **and** operation counts: OFF
no owned alloc/pack/read/restore, ON exactly the actual typed
native transitions with checked live byte accounting. Merely
launching `--help`, a harness that calls the desired functions
directly, or a fixed-profile replay would not count as delivery.

No code path, production default, upstream file, model or GPU was
changed or run in making this integration decision.

### Shared TurboQuant owner: the memory-first check

The product script scripts/serve-sage-a1p5.sh:54 defaults to the
existing owner and turbo4k3v, not raw Q8. For the pinned physical
KV2/D256 geometry the per-layer, per-token resident payload is:

| Actual or proposed format | K bytes | V bytes | Total bytes | Status |
|---|---:|---:|---:|---|
| Native Q8 OFF | 544 | 544 | 1088 | established |
| Existing Turbo3V | 544 | 200 | 744 | existing option |
| Existing Turbo4K3V | 264 | 200 | 464 | serving script default |
| SAW G64 + native Q8 V | 272 | 544 | 816 | private; no speed admission |
| SAW G64 + existing Turbo3 V | 272 | 200 | 472 | no compatible provider |

The last option is an arithmetic comparison, not an implementation.
It would already be 8 B/row worse than Turbo4K3V before accounting
for scratch. G64 needs V <=191 B here to improve the current row
payload at all; any candidate must also prove total resident bytes
after scratch, growth policy and allocation floor. Do not claim
a win measured against OFF when the active serving script
defaults to the more compact provider. Leave the memory-first SAW
option unregistered until a gain and compatible reader exist.

If such a format qualifies, the first meaningful typed change
would be one shared-owner storage descriptor selected by TurboQuant
before any allocation: immutable format ID/version, physical
geometry, component code/scale plane widths, row offsets, allocation
layout, supported read/store hooks and serialized row width.
Allocation, acceptance, read, save and load would all consume the
same checked descriptor. It should replace scattered binary
is_turbo4() choices for affected paths, not add another independent
seam or a mode value without a provider. Preflight rejects an
unknown requested format before hook install; Engine::open rejects
unsupported model/config before allocating that layout. The
engine/stream/sequence generation binds acceptance, not a globally
mutable mode toggle.

The native Saved envelope at conversations.hpp:591–595 currently
checks aggregate row width, state width and arithmetic length,
not a typed SAW format/version. Shared TurboQuant's distinct
currently shipped widths are an existing compatibility mechanism,
not an identity capability in general. A new typed descriptor must
reserve a nonconflicting native serialization identity or use a
versioned owned envelope, prove exact row width for accepted
geometry, externally bind payload identity, reject mismatch before
the first destination write, and test same-mode partial restore
followed by append. If authentic version binding cannot be
expressed in the unchanged native envelope without a proven
exclusive geometry/identity, reject restore for that mode or defer
it; do not overwrite padding or call a matching byte count proof
of packed schema. Current behavior is unchanged.
