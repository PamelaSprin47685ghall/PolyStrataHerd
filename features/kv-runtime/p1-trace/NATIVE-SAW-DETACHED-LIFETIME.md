# Private detached output lifetime (CPU-only)

After A's producer writes 17 and completes, a consumer on a different stream
may acquire A but not execute yet. B's producer can then write 29 and publish
B. Reusing A for a write of 99 before the old consumer retires makes that
consumer read 99; freeing A instead can leave it reading freed storage. No
arithmetic tolerance covers either error. An exact producer fence, a read of
the newest published index, and correct bytes in both outputs do not establish
retirement of the old consumer.

The private model serializes admission with one owner, two known effective
half-open backing spans, one consumer per slot, monotonic layout epochs and
operation serials, and exact per-operation producer/consumer stream and fence
identities. Within that device/context owner, fence identity is the underlying
event object, not a per-stream name. A pending reader or writer reserves its
event object, so another operation cannot record that same event even on a
different stream. Both slots' physical backing must be nonoverlapping even
if their indices differ. Lend reserves before handing off a pointer. Superseding
publication doesn't clear the old reader. Only an exact known-retired receipt
clears that reader, independently of operation success. A failed-retired
producer discards the candidate; unknown completion retains its reservation.
Success publishes only with the exact owner generation and no rollback behind
a newer publication. Rebind is fail-closed until every reservation is retired
and invalidates the old publication.

Integration requirements: the numeric IDs are not fence attestations. The
adapter must guarantee real allocation/mapping nonalias (including distinct
virtual addresses that can alias), monotonic unique owner lifetime and exact
device/context/stream/event-record identity, and record the completion fence
after the last use, never re-recording it while a receipt is pending. The
consumer must not escape its reservation or use a cached pointer after
retirement. Synchronize admission, submission and owner generation transitions
under the same owner. Keep both records and allocations alive when the launch
may have enqueued some work but the event was never recorded (including event
record failure): that is unknown retirement, not failed-retired. A proven
drain covering the last possible use can retire a failed operation without
publishing it. A successful query of an unrecorded, earlier, or externally
re-recorded event is not evidence of completion for this operation. Device
adapters must also prevent reuse by other owners; the private model tracks
event identity only within one serialized owner.
This model doesn't allocate/free anything, authenticate receipts, handle
concurrent host calls, promise progress after device loss, or wire into runtime.

The separate `native_saw_detached_handoff_witness.hip` now exercises that
handoff on actual guarded gfx1030 device allocations, two streams and real
recorded completion events. It reserves A before enqueueing the old read,
publishes B, rejects both reuse of A and cross-slot reuse of the pending
event, then reads A=17 after publication of B=29. Only after retirement may
it reuse A, whose new reader sees 99. A stale receipt is rejected. This is
a synthetic ownership witness, not a model-backed SAW merge or a speed
result. Extents, native provenance and retirement of any actual model
consumer must still be proved in an independent model-backed replay.
