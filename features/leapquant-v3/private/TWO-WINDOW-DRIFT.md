# What can generalize beyond the private p19 codec arm

The private canonical p19→p20 arm preserves addresses and proved one
codec adoption. It still stores the entire stock dense recurrent slab.
Neither the dense decoded capsule nor a protected codec staging
allocation by itself reduces resident state. Do not label it a memory
or throughput optimization.

## Representation and transaction contract

A bounded next feature could retain typed codec checkpoints for
inactive/evicted state and re-materialize a complete stock address
layout before admitting a new native session. That is a checkpoint or
retention feature with explicit save/load/snapshot qualification, not
an in-place replacement of stock sequence state. A live reduced
implementation needs different ownership/routing through all stock
readers. Do not expose private p19 pointer swaps to save, load,
sequence bind, batched or snapshot calls.

For one 128×128 matrix head the reference's logical populated rank-two
payload is 16,384 int8 residual bytes + 4,096 double factor bytes +
1,024 row-scale bytes + 8 global-scale bytes. Across 32 heads the
boundary is at most 688,384 B, excluding serialization, IDs, ownership
and vector overhead. Keeping one update with two 128-wide double
vectors and one double decay costs 65,792 B across heads. Against
2,097,152 B dense B.s, **at most 21 journal rows** (window ≤22 when
the mature one-window reference resets before retaining the boundary
step) keep even this optimistic full-rank-two logical payload below
dense. The same exact 98,304 B B.past is needed on either side.
Existing `Transaction` versions share immutable boundaries but copy
journals; retaining every tentative prefix can store a quadratic
number of journal entries within a window. A product must bound
speculative retention and measure what is actually serialized or
resident, not count just the int8 matrix or compare one version to many.

`Window::advance` returns the row computed before boundary re-encoding;
the new codec injection affects **subsequent** reads. Re-encoding and
changing the boundary identity are part of the same candidate state.
`Transaction::keep(n)` returns exactly its nth tentative version:
the prior committed value is not updated by later entries. Working by
induction on `advance`, every accepted version consists only of its
own prefix and not any rejected compression injection. The separately
observed old/new native loans and pure `pending_and_restore` tests are
existing evidence; no repeat was needed. In a real kernel admission
this does not guarantee safe GPU state swaps or retired readers:
accepted position, shape, both state planes and import/restore must
still be physically tied to one authorized owner before publication.

## Repeated perturbation is not necessarily self-erasing

For identical operands and one value column, let E be the difference
between approximate and exact state. The linear propagation is
`E' = decay (I-share*k*kᵀ) E`. If 0≤decay,share≤1 and ‖k‖≤1,
that matrix has operator norm at most decay: perpendicular to k its
eigenvalue is decay, while along k it is decay·(1−share‖k‖²). Summing
across columns gives the same Frobenius bound. With J_t the new
compression injection **only at a committed boundary**:

```
‖E_t‖_F ≤ decay_t ‖E_(t−1)‖_F + ‖J_t‖_F
‖δ readout_t‖₂ ≤ ‖q_t‖₂ decay_t ‖E_(t−1)‖_F  (before re-encoding)
```

Unrolling yields the initial error times all subsequent decays plus
each boundary's injection times the decays **after** it. A geometric
steady-state bound needs a proved uniform decay less than one or a
proved product bound; at decay=1 and k=0 the existing state error is
unchanged. RMS/SiLU and the full model cannot use the linear readout
bound as-is; further normalization and gate control are needed. If
later active inputs diverge, each differing projection/decay/gate
adds a forcing term not measured by this fixed-input recurrence.

`two_window_drift_test.cpp` uses one fixed rank-two/smoothed 5×4
fixture, two two-row windows and one exact uncompressed control. It
checks actual fresh injection magnitudes at both boundaries, separate
readout-vs-state accounting, the composed Frobenius budget, and an
interior unit-decay zero-key row that does not erase drift. This is the
smallest CPU decision missing from the existing restore tests; it is
not a quality threshold or a native repeated-activation result.
