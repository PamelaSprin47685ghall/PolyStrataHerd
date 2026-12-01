# One-shot host-only sparse handoff contract

The isolated helper models a hypothetical gate call on a detached
single-query tile. It neither calls nor claims the semantics of a
native fallback or writes to native att_. There is no flag, route,
model, HIP action, quality admission or speed claim.

Its scope advances fresh → ready → terminal. Ready requires a matching
engine/block/layer/stream/revision/eval/query and successful trusted
same-stream fence callback. Neither a pointer nor a callback boolean
attests a real device fence by itself. The opaque weak-owner ticket
cannot cross scopes, even if all visible metadata match. Callback
exceptions fail closed. Inputs, callback and serialized scope are
trusted: a malicious callback that independently holds and writes
native buffers is outside the model.

After consuming an exact ticket, mismatched candidate query/domain,
GQA or nonfinite candidate data select a byte-preserving copy of the
recorded original pre-gate input. Otherwise a value copy of the
candidate is used. The modeled original gate is invoked exactly once
on whichever detached input was chosen. An invalid observation
never runs a gate. Late gate exception or nonfinite result neither
publishes nor falls back/retries; the scope is already terminal before
the callback. Publication is a value return, so approval never aliases
the original bytes. Invocation count is an attempt count, not a
successful gate count.

The strict C++17 UBSan fixture checks that candidate failure still
takes the original operand once, stale/different-scope observation
takes neither path, late failure never republishes or retries,
recursion is terminal, and original bytes are unchanged. This tests
the handoff invariant only; real native output validation, support
attestation, gate ABI/execution, device publication rollback and
performance would need independent work.

Candidate payload is now a detached, sealed value bound to the
observation scope when staged. Reusing a tentative value from another
scope, even at identical public domain/revision, cannot select it.
A valid current observation in this situation still chooses the original
operand once. Negative inputs include cross-stream candidate and a
signed-zero original element; the test compares every original byte,
not merely float equality. This is scope provenance, not proof that a
trusted producer computed its tensor from the correct native bytes.
