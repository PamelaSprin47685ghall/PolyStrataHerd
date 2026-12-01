# Private integration: shared targets and completed state

## One installed hook per resolved target

The current registrar rejects duplicate seam names. The installer enumerates
selected seams and calls Dobby with the resolved target address. A name check
does not prove two different names resolve to different addresses. This is
a composition guard to design now, not an observed duplicate in jykj.

The private integration plan has one dispatcher for each resolved native
target. Register the dispatch seam once; SAW and BFLA are explicitly
exclusive as alternate readers at an individual call. HachiWare may be an
observer, with its own bounded capture and no implicit authority to mutate
K/V or suppress the native route. Reject unsupported combinations before
installing any hook. A CPU fixture should resolve two distinct names to
the same dummy function, reject the simultaneous selection, and accept
either individually. A future installer-level test should additionally
prove zero hook calls on rejection. Name or topology ordering is not a
substitute for ownership.

## Accepted is not completed

Pinned `Engine::eval` increments position after scheduling work; non-logit
evaluations do not run the final `cudaStreamSynchronize` used for requested
logits. Pinned `Engine::keep` can queue restoration and run additional
accepted tokens without a final sync. Position therefore authorizes a
logical frontier but is not a device-completion receipt.

A HachiWare publication needs both an accepted prefix for the exact
sequence/generation/revision and an event ordered after its capture copies
and any accepted replay. A same-stream consumer may use stream ordering
with the matching generation; a CPU or other-stream reader needs an
observed/waited completion before it can see the new bank. Return the old
committed view before both conditions are satisfied; reset, rejected suffix
or device error must revoke the pending ticket. Negative tests should
cover each of the two authorizations independently, stale epoch, and a
late success on a revoked ticket.

LeapQuant must preserve native convolution history `B.past` alongside
matrix state `B.s`; neither a successful matrix readout nor an accepted
token count substitutes for the other. Ordinary GDN update and speculative
`gdn_block_pass` have different behavior. Begin with native read-only
capture after ordinary non-speculative work, then test accepted-prefix
restore, reset and archive jointly with both native state components.
The existing single-head host bridge is not proof of this composition.
