# Host-only capture-to-bank provenance and transaction proof

## What is, and is not, attested

A successful publication ticket proves exact sequence, layout, revision,
retained frontier, lease, and recorded event. An ActiveBank's shape
validation proves each physical head is canonical, finite, sorted and
in the visible range. **Neither proves where the payload came from.**
For example, a finite vector copied from rejected absolute row 3 and
relabeled as accepted row 2 satisfies the existing public bank API's
shape and visibility checks. That API remains a host boundary for
trusted bank constructors, not a production-ready provenance checker.
The native diagnostic driver does not call it or build an active bank.

The new private exact-copy oracle takes a candidate list of retained
*positions*, not K/V arrays. It rebuilds every selected head from the
capture bridge's exact committed row copies. This checks source binding
and eviction-as-selection (removing positions from a replacement bank),
not a specific rank, EB policy, factorization, future provider implementation
or physical memory reclamation. A compressed bank requires its own
trusted derivation and a reference comparison against captured data.
There is currently no engine allocation eviction here.

## Proof conditions

1. The engine adapter serializes bridge operations, copies each layer
   from its actual scratch on the owning stream before reuse, and calls
   capture only after confirmed transfer completion. A trusted caller
   supplies canonical layer identity and shape. The host bridge cannot
   authenticate a raw pointer or stream_copy_complete on its own.
2. A lease starts at committed position C. Capture copies only its
   proposed interval into separate host spool; ordinary reads refuse
   positions >= C. An accepted prefix of k rows changes the frontier
   to C+k. The exact-copy oracle then rejects every retained position
   >= C+k and reads each accepted position using its actual layer/head
   offset. A rejected suffix cannot enter via relabeling because no
   external values are accepted. Use the composed exact initialize/publish
   helpers to keep the copy private through publication; if an inspected
   bank is mutated afterwards, its former proof is lost. A retry overwrites all captured layers
   for its own lease; stale same-frontier leases cannot supply a view.
3. A ready ticket is an AND, not either evidence alone: acceptance of
   the exact frontier plus a successfully recorded event, completed on
   the correct device/stream through its matching recording identity.
   The engine position itself is insufficient. All accepted replay and
   required producer copies precede this event; system-scope visibility
   must be preserved. After logical revocation, a late event is only
   useful for physical drainage; it cannot authorize release. On
   ambiguous device failure the private adapter must invalidate and
   poison/discard; a failed event is not safe buffer reuse.
4. Building a bank is not publication. The bridge checks the ticket again
   and the bank validates then compare-and-swaps the exact old snapshot.
   Consumed, wrong-layout, discarded, superseded, or reset-generation
   authorization fails. The current contract permits *only one* revision
   from the old bank; a missed window can leave an unchanged old bank and
   cannot silently catch up. A new explicit rebuild policy would need a
   separate proof.
5. Logical eviction cannot free a bank while readers hold its immutable
   snapshot. In the CPU model their shared pointers retain old bytes.
   A device adapter must similarly retain allocations/events until all
   relevant consumers retire, or use equivalent fenced reclamation;
   same-stream ordering does not automatically cover another stream or
   CPU. Publication consumes the ticket, and the event slot detaches and
   retires only after completion and consumer release. Drain or leak on
   uncertain closure, never free potentially live scratch.

The adversarial regression verifies shorter accepted prefixes with a
physically captured rejected suffix, both orders of completion and
acceptance, source-distinct test payloads, exact immutable old-bank
lifetime, duplicate/reordered/uncommitted selectors, and stale/consumed
and rolled-back same-frontier tickets.

The separate optional RoPE oracle covers the orientation of one
informative component pair and unchanged tail in one committed text row.
It does not corroborate all other rotated coordinates, tensor provenance
for arbitrary bank constructors, ranking quality, quantized values, or
event-order inference. Passing either oracle cannot certify the other.

## Factorized handoff: separate source and authorization

A standalone counterexample (factorized_bank_provenance_counterexample_test.cpp)
uses the actual CPU factor and materialize functions. Accepted row 2 has pre-RoPE
K=(2,0), V=(7,0). A rejected prepared row 3 has K=(3,0), V=(99,0). Ranking or
shape checks alone cannot detect if row 3 was factorized at rank one and its
factor row subsequently labeled 2. Both reconstructions have identical finite
shapes and causal labels, and both apply correct RoPE at absolute position 2.
With only one retained row the attention weight is exactly one: 99 versus 7
is a source error, not factorization error. Substitution from another sequence
generation at the same absolute row would evade the same shape-only checks.

Future trusted intake must bind the actual committed K/V bytes to the source
snapshot and immutable factor-row position mapping, with generation, layout,
revision, model, tensor domains and physical-head metadata. Prevent an
independently editable label list; finite factors or a digest of labels alone
prove no payload provenance. Selection must honor committed and per-query
causal bounds, must-have positions and declared retention budget. No added
rotation on V; K receives model RoPE once and at the actual absolute position.
For factorized data, use the exact-copy oracle as a separate provenance and
attention reference, not as evidence that this derivation was used.

Publishing still requires exact authorized lease frontier plus successful
matching system-scope event completion after the accepted producer/replay;
neither supplies the other. A canceled or replaced lease's event remains
eligible for physical drain only and cannot certify the same-frontier retry.
Replace only the exact old immutable bank and reclaim it after old consumers
retire. No factorized bank is wired or published by this counterexample.

### Bounded private CPU bound-factor adapter

CaptureBoundFactors binds one physical head and one live, completed
publication ticket to factors that it constructs internally from the
committed CaptureBridge copies: normalized pre-RoPE K and original V
only. The capture identity, sequence/slot, layout/revision/frontier,
lease/serial, absolute ordered factor IDs, physical layer/head,
dimensions and domains, and externally qualified model and RoPE
identity must match again before reconstruction. An external database of
labels cannot inject factors or matrices into this API. Model and RoPE
digests still require trusted independent qualification; CaptureBridge
does not attest them by itself, and this adapter is not an archive or a
source-authentication boundary for untrusted metadata. Calls remain
serialized and attached to the same live capture object/generation.

The CPU reference implements only bounded (up to 128 committed rows)
ordinary text, non-axis, non-frequency, non-YaRN rotary geometry. The
old column-Jacobi path remains bounded to 64 channels and its explicit
slice must include every rotated channel. For an exact 256-channel
physical head the private adapter now reuses the certified row Gram
solver with at most eight selected committed rows. It forms an at-most
8-by-8 Gram matrix (`O(n²d)`), uses at most 32 bounded Jacobi sweeps
(`O(32n³)`), and forms the thin factors in `O(nrd)`, rather than
fitting a 256-by-256 column eigensystem. The existing certification
rejects numerical zero-rank, ambiguous cutoffs and uncertified factors;
the accepted K and V ranks may differ. This is not a scalable solver
for larger banks. The adapter rotates reconstructed K once at each absolute row and never rotates
V. It refuses a query before **any** basis-fitting row, even if the
selected support consists only of an earlier row: low-rank fitting on a
later row can influence all earlier reconstructed rows. Causal labels
on output alone are not proof of causal factorization. For a simple
rank-one example, an earlier value (1,1) reconstructs exactly if fitted
alone. Fitting it jointly with the orthogonal, larger later value (4,-4)
makes the top basis parallel to (1,-1) and projects the earlier row to
zero. Keeping only the earlier row at attention time does not undo this
future dependency. Both fitting and selected source ranges are checked
structurally before reconstruction;
no quality threshold substitutes for an identity, shape, or domain check.

The strict CPU composition test covers completed/accepted ticket ordering,
real typed pre-RoPE K and original V extraction at the requested physical
head, rejected suffix selectors, a selected row with a future fitting
basis, wrong rank-row binding, same-shape stale generation/layout/head/
rotary policy/domain requests, and same-frontier ticket supersession.
Its full-width synthetic branch independently checks the 0/128 RoPE pair,
an unrotated V sentinel at channel 255, both zero-energy rank failures,
future fitted-row refusal and same-frontier ticket replacement.
This is a host proof adapter only. No actual active bank is published,
no pinned GPU operation is invoked, and no real factor precision
benchmark or live qualification is claimed.

### Private factor-to-bank composition

`factorized_head_bank.hpp` composes the bound D256 factorizer with the
existing ticket-gated CPU publication. Only one head is materialized from
factors; the other 19 are exact captured controls. Inputs cannot inject
arbitrary factor payloads. A new read is admitted only against the exact
live bridge, sequence, epoch, current immutable snapshot, and its fixed
last committed query (the full fitted prefix is causal for that query).
Anything else takes the diagnostic's original-route callback without
reading the bank. An already admitted reader holds its own immutable
snapshot; the route holds a weak pointer and cannot delay reclamation
after replacement and the final reader's release.

The focused host fixture crosses same/new generation in logical slot 0
with no/one pending reader. It distinguishes the former value 17 from
29 or 99 in the successor, checks exactly-once original fallback,
rejects publication before exact producer completion and rejects ticket
replay. It demonstrates immutable host snapshot ownership, not physical
device slot reuse or a production attention call. The private callback
does not replace general causal gathering, cache admission or an actual
event-backed native fallback.
