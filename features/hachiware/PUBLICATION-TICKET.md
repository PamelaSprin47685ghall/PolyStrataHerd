# HachiWare private capture completion ticket

`CaptureBridge(..., true)` enables ticketed active-bank publication without
changing the legacy CPU-only capture probe. In ticketed mode neither old
unticketed publication API is accepted. A ticket binds one live sequence slot,
engine/sequence generation, layout generation, base and target revisions, base
frontier, exact retained frontier, and the originating reservation. The gate
must belong to a single serialized adapter for that sequence.

1. Allocate the bridge for the current generations. Reserve the ordinary
   capture lease and its proposed exact retained prefix. Run native attention
   once; arrange all capture copies under stable ownership of their source
   scratch. If retention requires replay, producer ordering must include the
   accepted replay and any required capture copies.
2. Record a real completion event on that producing stream after all those
   operations. Record its device, stream identity and unique increasing
   recording token in the gate; a recycled event handle is not a recording
   token. Keep the event and staging ownership live until completion or a
   separately fenced cleanup. The ticket API does not issue GPU commands.
3. Report actual event completion (after waiting or observing success), not
   launch success or a host-position increment. Separately pass the actual
   retained position to `CaptureBridge::commit`; the bridge accepts only that
   exact target epoch, after all layer captures and ledger validation. A
   short acceptance revokes the ticket to the original full prefix. For
   a partial-retention implementation, the correct retained frontier and
   ordering must be independently known; never relabel a rejected ticket.
4. On both conditions the new bank may be published against the old immutable
   snapshot at the same frontier. Until then a reader sees the previous
   bank (or no bank during initialization). Independent direct reads of the
   host capture copy use their existing per-layer stream-copy validation and
   are not a way to acquire the next active bank.
5. Discard, failed completion, superseding lease, and explicit revoke remove
   authorization. A real runtime failure with unknown native mutation must
   also take the existing poisoned/discard path; a failed event is not proof
   of safe cleanup. Reset/recovery revokes pending work, drains resources as
   needed, and creates a new bridge with a new sequence generation. Old
   snapshots can remain immutable but do not belong to the new sequence.

The bridge and gate are not thread-safe as state machines: serialize their
operations at the caller. Sharing a previously acquired immutable bank
snapshot is different from concurrently walking the bridge. The initial
profile continues to reject native graph, recorded, speculative, and
ring modes; discarded-suffix behavior is a CPU negative, not admission
for speculative engine execution.

The safety invariant follows from the two flags in the pending record.
Only a successful observation of the exact recorded device/stream/token
can set completion, and only authorization of the exact ledger frontier
can set acceptance. Publication also rechecks the current frontier and
consumes its ticket, so neither event arrival order, a stale observation,
nor a rejected suffix is enough to publish.

The CPU test exercises both evidence arrival orders, wrong stream/device,
not-ready, double/recycled observations, accepted shorter prefixes, wrong
layout or revision, late failure/success, and a reset-generation mismatch.
It mocks ordered completion reports; it does not verify real HIP ordering,
capture the native stream, change any installed seam, or qualify concurrent
installation/serving.

The [HIP 7.17 event contract](https://rocm.docs.amd.com/projects/HIP/en/docs-10.2.0/reference/hip_runtime_api/modules/event_management.html)
allows a never-recorded event to return success from query or synchronization,
and does not define re-recording while an earlier recording is pending. The
device adapter must bind a token only after a successful record call, must
not count a query success for an unrecorded slot, and must not reuse that
slot until the previous use and its consumers have retired. Preserve a
system-scope fence for a CPU or cross-device consumer; an event created with
a disabled system fence is not proof of host visibility. These belong in the
first mocked adapter negatives before running real device capture.

## Optional event slot facade

`publication_event_slot.hpp` implements one serialized event slot. Only
successful `record_system_scope` creates its monotone recording identity;
then the slot binds that identity to the specific bridge and publication
ticket. Observe never invokes the backend for an unknown or detached
ticket. Revocation separates authorization from device cleanup: drain may
query a revoked or unbound recorded event, but cannot report it to the
bridge. Retirement needs observed completion, explicit bridge
detachment if bound, and confirmed consumer retirement. A failed HIP
record or query quarantines the slot until separate fenced teardown.
After a successful bank publication, call slot revoke to detach; the
bridge may already have consumed the ticket and report stale, but the
slot remains detached. One bridge should use one slot or a common
monotone allocator across slots. Reset must retain old events/resources
until independent cleanup; a new bridge/generation does not drain them.

`hip_publication_event.hpp` provides the private HIP backend: create with
`hipEventDisableTiming` only (preserve system scope), require active
device and real stream device to match, and record after the producer
has queued all relevant work. Keep the backend alive through the slot's
lifetime and close it explicitly after retirement or external fencing.
No GPU call is made by the standalone mock test; the HIP backend was
syntax-checked against the pinned ROCm headers but is not wired to Sage.
