# Active LeapQuant: device-local transport decision

**Do not stage a multi-window model run on the current canonical design.**
The one-row p19 witness validates a private mechanism. Making its transport
device-local removes test overhead but does not turn it into an acceleration
of stock. The cold ownership blocker is independent and remains closed.

### What can be amortized, and what cannot

- The p19 wrapper allocates device candidate matrix, mutable QKV/gates,
  gated output, a pinned decoded matrix and three events. It blocks to
  compare native inputs, imported matrix, candidate output and canonical
  readback before stock W_o, then reads back the outer endpoint. Persistent
  preallocated disjoint scratch, same-stream sequencing, one terminal host
  wait and grouped receipts could remove allocations and host round trips
  **relative to the diagnostic wrapper**. These are not costs paid by stock.
- The unchanged `gdn_step` already shares the state load/store over all rows
  in one native call. It uses a dense native matrix and does not consume
  packed factors/journal. Repeating or batching calls cannot amortize
  against a false baseline of one independent full dense round trip per
  token when stock does the batch in one call.
- Layer 0 contains 524,288 FP32 matrix cells, 2,097,152 bytes (2 MiB).
  For a general live boundary, standalone dense→packed→dense with native
  recurrence unchanged adds at least a full dense source read and full
  dense write as logical device traffic (4 MiB per boundary), excluding
  packed accesses, recurrence, scratch and gate/output. At even W=22
  this is ~190,650 logical bytes per token **added**, not a measured
  DRAM rate. Staging/committing a disjoint completed matrix separately
  adds another full matrix read+write if not fused into publication.
  A hypothetical fused consume/decode is no longer the unchanged stock
  recurrence and needs its own cost/accuracy proof.
- Existing HIP primitives use single-head FP32 Views, separate
  readout/materialize kernels, and only launch status. They do not parse
  the admitted FP64 archive, implement fixed rank-2 encoding, perform
  device-window mutation/GDN output, or prove terminal correctness.
  The existing exact encoder computes the symmetric Gram matrix with
  33,816,576 scalar product terms at 32 heads and D=128, **before**
  Jacobi sweeps, residual reconstruction, smoothing or quantization.
  Replacing it with a cheaper device encoder changes the algorithm and
  cannot inherit the p19 numerical/quality evidence.
- Same-stream ordering by itself proves only dependency, not content
  validation. A device predicate can suppress a canonical copy, but then
  stock W_o would consume stale gated data unless execution is blocked or
  fail-stop before that consumer. The current host authorization is not
  redundant. A device-local transaction must qualify a guarded consumer
  or retain a blocking host wait; it cannot use a delayed status check
  under the current fail-stop contract.

### Reopen only for a different computational path

The credible performance hypothesis is to **replace** the dense update
within a bounded window with a packed-native GDN path, not transport a
quantized matrix back to an unchanged stock call more efficiently.
It must produce the same typed pre-W_o contract, keep accepted/reset
position and exact stock convolution history, and either remain private
until successful terminal acceptance or enforce failure before consumption.
Materialize into stock's contiguous form only at a truly required
boundary, or demonstrate a separately justified fused equivalent path.
Active stock allocation remains charged even if intermediate traffic falls.

Before any model test: derive an amortized comparison on identical row
partitions. Count readouts (both k and q), head tiling and reuse, residual/
journal traffic, packed encode/decode/reset, canonical publication and
event/dispatch costs, against the actual fused stock GDN state kernel.
A generic packed readout launched per head and projection has no evidenced
advantage; require a concrete batched device layout/algorithm with a
positive end-to-end cost hypothesis and a new fixed numerical envelope.
If that hypothesis does not survive paper accounting plus an independently
approved recurrence-only micro, keep LeapQuant private/diagnostic. Two
real model windows would answer drift/composition but not this design gate,
so no image, model or device run is staged.
