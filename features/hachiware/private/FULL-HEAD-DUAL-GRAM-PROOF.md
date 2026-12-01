# Full physical head: bounded dual-Gram reference path (design only)

The current committed capture-to-factor proof admits a 64-channel prefix of
one physical head because the existing column-side CPU factorizer is capped
at 64 columns. Do not raise that cap or present the prefix as a full Sage
head. This design instead moves the eigenproblem to retained-token space;
the first executable probe is deliberately only two rows and does not
publish a bank.

## Shape and exact argument

For each physical layer/head and each domain independently, let X be the
true captured source matrix of n committed causal rows by D=256 physical
channels. X_K consists of normalized pre-RoPE K and X_V of original V.
These are not concatenated, mixed across physical heads, or copied from
an existing post-RoPE attention plane. Select a stable factor set before
fitting, with duplicate-free absolute IDs in canonical order, and
bind the accepted source epoch, generation, stream completion and
identity metadata described in COMMITTED-EVICTION-PROOF.md.

For nonzero finite scale s=max(abs(X)), form Y=X/s and G=Y Y^T of shape
n by n. Diagonalize real symmetric G and take the leading positively
separated r columns U_r of its left eigenbasis. Save the thin factors
U_r (n by r) and T=U_r^T X (r by 256), where T already folds singular
weights into the right factor. Then the reconstructed rows are
U_r T = U_r U_r^T X. Because G and XX^T differ only by the positive
scalar s^-2, this is mathematically the rank-r truncated SVD projection
when the cutoff is separated. No division by a small singular value
is needed. The original 64-column factorizer is used only as an
independent overlap comparator on small matrices.

Never fit rows later than the particular query/accepted prefix this
bank is meant to replay. Even if future rows are not selected, their
influence can leak into the fitted basis. Apply native-policy RoPE once,
after materialization of pre-RoPE K, using every pair in the actual
n_rot geometry and its absolute row ID; V is never rotated. The dual
basis changes only reconstruction, not positional policy. Reject an
unsupported RoPE geometry or provenance mismatch before evaluating
fit. Do not apply a second rotation to post-RoPE output.

## Scratch accounting and numerical proof obligations

For a future bounded n<=128 implementation, one explicit sequential
work budget in binary64 is two n-by-n work arrays (Gram and in-place
eigenvectors), n eigenvalues, and three D-vectors for assembly,
compensation and row reconstruction: 8*(2*n*n+n+3*D) bytes, **263 KiB**
at n=128,D=256, excluding factor output, acquisition buffers, scalar
stack, and any eigensolver-specific extras. This is a target budget,
not measured full-solver RSS; an eigensolver that needs more arrays
must account for and enforce them before launch. Captured rows can be
viewed/streamed under the frozen source snapshot; if staging a complete
copy, count n*D*sizeof(source element) per present matrix separately.
Retained output costs 8*r*(n+D) bytes per fit in binary64; K and V
can reuse scratch but retained K/V factor outputs are both charged.

The two-row executable probe uses a genuinely measured named stack
workspace: 4 Gram doubles, 4 left-basis doubles, 2 eigenvalues and
one 256-double projected row = 2,128 bytes by sizeof. The two public
2-by-256 test I/O arrays consume another 8,192 bytes, reported
separately. This accounts for named workspace, not scalar stack,
iostream/libm internals, or a future n-dimensional solver.

Gram formation squares singular-value conditioning. A certificate must
bound scaling/accumulation and eigensolver residuals, reject a negative
spectrum outside numerical error, and treat only tiny residual-sized
negatives as zero. Use convergence, basis orthogonality and explicit
eigenpair residual checks, and require positive rank plus a separated
cutoff for deterministic top-r qualification. Do not compare individual
eigenvectors at degeneracy or hide ambiguity in a guessed tolerance.
A cutoff-straddling repeated/marginal cluster must be rejected by the
private profile or explicitly retained in full within budget. Check
spectral/factor reconstruction against a separate bounded reference
before scoring downstream quality. The probe's fixture epsilon is a
CPU test convention, not the deployed numerical bound.

The standalone strict CPU test compares against the existing independent
column-side factorizer at n=2,D=8; checks rank-one exactness on an n=2,
D=256 correlated matrix and rank-two exactness on a distinct case;
and rejects rank zero, zero/deficient input, ambiguous tie cutoff,
indefinite/non-symmetric spectra and nonfinite input. A tolerance-sized
tiny negative eigenvalue is clamped only in the explicit toy case.
No GPU, real captured factor bank, or product path is enabled.

## Bounded CPU implementation (1–8 causal rows, one physical head)

`full_head_row_gram.hpp` adds an isolated diagnostic fitter, not a replacement
for the existing 64-slice reference. The public entry in this private header
pins the bridge's exact current immutable snapshot and requires the latest
epoch/frontier. For the selected physical head every retained ID must be
strictly increasing, committed and no newer than the diagnostic query. For
every channel it compares native post-RoPE K and original V against the current
bank, including signed zeros and a finiteness check. The fit matrix is then
built from the actual bridge capture (normalized pre-RoPE K, or original V),
never from caller-provided tensors. Snapshot identity does not suffice:
a raw publish with the right epoch, shape and wrong finite V is rejected.
This qualifies only the checked head against the trusted bridge, not other
heads or an external capture source. These calls are serialized, not a
concurrent-reader or device API.

Cyclic Jacobi (at most 32 sweeps) diagonalizes the scaled Gram matrix. The
solver checks row-sum norms of the full residual `G U - U Λ` and
`UᵀU - I` against fixed reference thresholds, rejects material negative
spectrum, zero/unresolved requested rank or a near-tie spanning the selected
cutoff. Ties wholly within the retained subspace are allowed (the projector,
not the choice of basis in a tied eigenspace, matters). With
`τ = ε ||G||∞ (16 D + 32 n)`, the diagnostic requires residual ≤ τ/16 and
orthogonality defect ≤ 64 n ε; the last retained value must exceed τ, and a
cutoff between retained and discarded values needs a gap greater than 2τ.
These are diagnostic numerical guards, not an outward-rounded certificate
of the exact eigensystem or a production accuracy threshold. The output is
`U,T` with `T = UᵀX`, no division by small singular values. Fitting does
not rotate K, reconstruct attention, publish factorized banks, qualify model
RoPE or validate the 128-row proposal.

The focused regression exercises the 8×256 non-diagonal full-rank case and
checks reconstruction; a tied cut vs an uncut tie; zero rank, excessive rows
and infinity; and a committed partial-capture exact-bank comparison at
absolute positions 1/2, including reconstructed K/V, future row, stale snapshot,
same-content impostor, bank epoch lag and wrong finite raw publish. The test
prints named fixed arithmetic storage, not an empirical stack high-water mark
or a production memory figure. No LAPACK, HIP, runtime or CMake registration.
