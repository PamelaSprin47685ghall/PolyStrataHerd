# BFLA fixed-score omission diagnostic

`omitted_mass.hpp` is a CPU-only approximation diagnostic. It accepts one
query position/physical head, fixed already-scaled scores in absolute row
order, and one exact decoded native Q8 V representation, shared between
full and retained attention. It neither recomputes K/Q, changes any
production route, nor relaxes any acceptance threshold. The producer must
attest that scores and V rows correspond to the same query, layer, backing
and committed/provisional lifetime. The host cannot discover that identity.

The supplied retained/mandatory sets must be strictly ordered absolute
IDs within [0, q+1), and every declared mandatory row must be retained.
The GQA mapping must satisfy physical head = floor(query head/8).
Runtime callers must supply the actual mandatory sink/local/current set
from the prior structural policy; this diagnostic does not infer it.
The isolated [0,0,8] example deliberately makes its last row optional to
demonstrate the arithmetic. The diagnostic rejects invalid support before
consuming any score or V byte and ignores visible-ready storage after q.

Let A be the full softmax value, K the value renormalized over kept rows,
and D the value renormalized over dropped rows. With omitted probability
mass m, exact real arithmetic gives A-K = m(D-K). Each coordinate of K and
D is a convex combination of values in that coordinate, hence
|A_j-K_j| <= m(max_j V - min_j V), with min/max taken for coordinate j
over the entire visible prefix. Full support has m=0 and D is not defined;
the returned zero placeholder is marked by dropped_nonempty=false.

Use the common visible maximum before computing exponentials; accumulate
kept and dropped common-shift masses separately, and compute
m = dropped_mass/(kept_mass+dropped_mass) directly. No subtraction of large
absolute log normalizers or subtraction from 1. For K and D means use
each group's own maximum so either remains computable even when the other
group dominates enough to underflow common-shift mass. Full output uses a
separate common-shift weighted sum, not the algebraic identity being
checked.

These are floating diagnostics, not certified outward interval bounds:
long-double exponentials, mass/weighted sums, division and subtraction
round. Residuals and apparent bound excess must be interpreted with
roundoff (the small pinned fixtures allow 256 long-double eps times a
unit-or-magnitude scale), not with exact comparisons or a new gate.
Even when m is accurately nonzero, A-K may round to zero. Beyond the
format's exponent range m can also underflow to zero; this is not proof
that no rows were omitted. Large offsets already rounded into input
binary64 scores cannot recover distinctions lost before this helper.
