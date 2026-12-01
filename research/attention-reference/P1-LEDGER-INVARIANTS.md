# KV ledger: prefix and addressing invariants

Scope: the host bookkeeping in `herd_kv/contract.hpp`, not GPU memory or the
separate P1 diagnostic owner. Assume a single serialized ledger per live
sequence, a unique sequence generation at recovery, and unchanged
constructor capacity `C`.

## Committed prefix

Let `c` be the committed frontier, `r` the revision, and (if present)
`(c,n,v)` the pending reservation's starting row, length, and validated
prefix. Until poison, the invariant is `0 ≤ c ≤ C`, and a pending
lease satisfies `1 ≤ n ≤ C-c` and `0 ≤ v ≤ n`. Only
`[0,c)` is visible. Proof by induction over operations:

- Initially `c=r=0`, with no lease. A successful reserve checks the
  endpoint `c+n` and the next ID and revision for overflow. It does not
  move `c`; the new range starts at `c` with `v=0`.
- Validation matches the entire current lease (sequence, epoch, ID, range)
  and only increases `v` within `n`. It does not publish.
- Commit must match that lease and keep `1 ≤ k ≤ v ≤ n`.
  Therefore `c+k ≤ c+n ≤ C`, the addition cannot wrap, and the
  new visible interval is exactly `[0,c+k)`. The reserved suffix
  `[c+k,c+n)` remains invisible. Commit revokes the lease and advances the
  revision, so an earlier read plane cannot be reused with the new epoch.
- Discard never moves `c`. A benign discard does not change the epoch,
  but a subsequent lease gets a different ID, even if it reserves the same
  range. A possibly corrupt discard revokes the epoch and permanently
  poisons this ledger; all its reads and mutations fail closed.
- Error returns from reserve, validate, commit, and discard do not mutate
  the ledger. Revision increment in commit or corrupt discard is safe
  because reservation rejected a maximum revision, and nothing else can
  advance it while this lease is live.

## Addressing

For a nonempty plane, let `n` be its range count, `h` its heads, `R` its
row stride, `H` its head stride, and `V` the bytes per vector. For row
`i<n`, head `j<h`, and byte `b<V`, the offset from `data` is
`iR+jH+b`. All quantities are nonnegative and its maximum is one less
than `(n-1)R+(h-1)H+V`. The implementation checks every multiplication
and addition needed to form that extent, and checks it against the reported
byte size. It also checks `H >= V` and `R >= (h-1)H+V`, so distinct
logical vectors cannot overlap. This reasoning assumes the caller's
`data` really points to a live allocation at the first row of this plane;
the ledger cannot authenticate pointer provenance, reported size, domain,
stream completion, or device-side addressing. Physical writes must not
overwrite committed rows, and the adapter must serialize storage publication
with the ledger. These are obligations, not conclusions of this proof.

The host boundary regression exercises an endpoint at UINT64_MAX, rejects
wraparound, verifies stale/partial publication cases and poison, and checks
representative stride overflow and out-of-bounds planes. It is supporting
evidence, not a proof of the live adapter.
