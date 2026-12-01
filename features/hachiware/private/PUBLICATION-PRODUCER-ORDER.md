# Producer ordering is a separate proof obligation

For a particular lease, a successfully recorded event and a correct accepted
frontier are **not sufficient**. The completed event orders only operations
preceding its record on that stream. There is no happens-before relation
from producers submitted after it (or unrelated streams without a join) to
a waiter on that event. Neither flags on the event nor a unique recording ID
prove the position of the record within the producer stream.

The raw private Hachi `CaptureBridge`/`PublicationEventSlot` API relies on
the trusted caller's ordering contract. It does reject a commit before all
K/V copies are certified, but it does not tie the capture milestone to event
record placement. The standalone host counterexample records the current
ticket while layer 39's copy is not even submitted, then completes and
captures layer 39 independently, and submits accepted replay after the
record. Matching event success + exact host accept sets publication_ready
even while the accepted replay is outstanding. **No bank is published in
the test.** Thus do not treat the raw API as a portable producer-order
enforcement boundary. Its reservation/authorization check and its
never-recorded-handle defense are different invariants, not defective here.

## Existing isolated original observer path

Static audit of `qwen35_capture_observer.cpp`:

1. The runtime guard binds the same real stream and device, verifies its
   unsupported path exclusions (including draft/recording/auxiliary decode),
   and the observer enforces its no-speculation CaptureBridge profile.
2. Each tapped layer invokes its original native attention/store once, and
   queues the native normalized K recomputation and all observation copies
   on that same stream. It synchronizes before passing those exact host
   copies to the bridge. The outer eval returns before the observer accepts
   the full layer mask and exact native position. This is full native
   acceptance, not a speculative rollback/replay path.
3. Only after that does the observer record, synchronize the same stream,
   and observe completion. It then commits the exact host frontier.
   If the macro-only singleton witness is present, it executes here with
   the live ticket; this is read-only. The observer revokes and retires
   without publishing a bank. Runtime error/unknown closure fails closed.

Thus the isolated source orders its actual last producers before the
record and has a separate same-stream fence. An earlier/later event with a
matching identifier is not independently sufficient, and this static proof
does not certify future asynchronous or speculative producers.

## Candidate rule for a future publisher, not implemented here

Mint a one-shot opaque producer milestone inside the trusted sequencer
after the last native producer, final copies, and (where relevant) **accepted**
replay on the actual stream. It must bind sequence generation, exact
lease/accepted interval, producer phase, stream/device and slot generation.
If any producer used another stream, place an explicit completion join
before minting it. Permit no further producer affecting this payload after
that milestone. Record immediately from the milestone (or in the same
encapsulated command), then expose only on accepted-lease validation and
completion of that recorded event. Consume/revoke the milestone on failure,
discard, retry or generation change. A caller-supplied boolean, observed
event status, or equality of frontiers cannot substitute for this sequencing.

A discarded ticket cannot authorize a same-frontier retry. Its late
matching success can only retire its old recording after detachment and
consumer retirement; the new lease needs its own qualifying recording.
The counterexample test separately exercises this drain-only behavior.
No runtime, candidate, or production bank change in this audit. No
provenance or recording identity asserted for any projected fixture.

## Private CPU milestone adapter

`producer_milestone_gate.hpp` implements a no-bank sequencing experiment,
not a live runtime change. A gate binds one bridge/sequence/stream/device
lifetime, and a monotonic exact ticket. The only transitions able to mint
its internal (unexposed) seal are:
`final_copy(trusted_enqueue)` then `accepted_replay_and_record(trusted_enqueue)`.
After successful replay enqueue the latter records immediately, from its
internal state, before returning to the caller. Early, repeated, reentrant
or ticket-mismatched calls cannot manufacture the seal; failure is either
drain-only (for a stale recording) or quarantine (if producer completion
is ambiguous). The fixed command descriptor binds the actual accepted
interval and the stream/device for both producer callbacks. Callbacks must
belong to the trusted sequencer and really enqueue, with an explicit join
for any producer on another stream. They cannot initiate new work affecting
that payload after returning; generation/lifetime remains serialized.
This is sequencing rather than attestation of arbitrary external code.

The raw low-level bridge still performs exact lease/sequence association
and acceptance+event observation. Since it exposes no read-only check for
a pending ticket, a stale initial ticket unknown to this private gate may
perform work and physically record if offered by a broken trusted caller,
but the bridge will reject binding and it cannot make the diagnostic
ready. Use only a ticket obtained directly from the current reservation.
Retirement requires old slot closure and consumers retired; it does not
authorize the replacement. No changes to the low-level raw contract,
runtime or observer binary, or claims about deployed execution.

The private `diagnose_milestoned_prefix` composition obtains its bridge
and exact current ticket from the sequencing gate, and requires that
the gate itself observed its slot before asking the bridge for its
accepted frontier. A raw host completion observation and an old saved
diagnostic result cannot act as this input. The fake-stream regression
marks the first record completed, discards before commit, and retries the same
logical frontier with a distinct lease/serial and distinguishable V
payload. It rejects the old event, early records, an injected raw
completion and the not-yet-completed replacement, then verifies only
the fresh lease's full-head result; after detach that result is evidence
only. This remains a serialized private CPU proof with no bank.
