# CPU admission for resident SAW shadow backing

This is independent, uninstalled bookkeeping for a proposed private
resident shadow. It explicitly does **not** admit a longer native context:
positions remain capped at 128 even if the backing uses a larger logical
layout. The test follows the existing exposed 19+1+32 scheduling contract
through endpoint 52 using synthetic packed reports and arithmetic. It
does not read the model, launch a runtime, or compare native logits.

The binding fixes engine, producer stream, active device, sequence/slot,
layout generation, arena and two scratch address spans. It rejects
unaligned, wrapping, overlapping or stale ranges, and budgets pack/tile
scratch separately from the arena. Each of the ten layers requires two
ordered physical head receipts with exactly the same read-only native
FP32 source pair for both heads. Each receipt carries all four canonical
K/V code/scale slices; shifted but otherwise legal in-arena V bytes are
not interchangeable. Source aliases with another source or writable
backing are rejected before publication.

A whole exact span remains invisible to ordinary reads until the
completed matching native endpoint. Per-head completion, canonical
range checks and complete coverage only authorize a lease-local view.
A changed binding before or after a tile makes the read stale and
preserves the external result buffer. An endpoint or capture receipt from
the wrong owner/generation, or with unknown retirement, poisons the
gate; it does not allow retrying on those addresses. Actual allocation,
fence completion, pointer retention and orderly retirement remain device
adapter responsibilities. The load callback is trusted to use the bound
allocation/slices it receives, not an arbitrary substitute.
