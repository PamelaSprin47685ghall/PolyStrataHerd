# Attention diagnostic on identical, verified support

Let p=softmax(s) and q=softmax(s+delta) be the native and reconstructed
weights over the **same ordered causal support**. Scores are in effective
logit units after the same positive scale; different support, layer/head,
query position, phases, or provenance are not compared here. All finite
values refer to one V coordinate. This isn't a model quality or serving gate.

## Sharp total-variation bound

Set L_i=exp(delta_i), m=min L, M=max L, and mu=E_p[L]. Then
q_i/p_i=L_i/mu. Total variation is
(1/2)sum |q_i-p_i| = E_p[(L-mu)_+]/mu.
If m=M, the two distributions agree. Otherwise the positive-part function
is convex and lies below the chord joining its endpoints on [m,M], so

    E_p[(L-mu)_+]/mu <= (M-mu)*(mu-m)/(mu*(M-m)).

Maximizing this expression for m<=mu<=M yields mu=sqrt(m*M) (the
derivative has the sign of m*M/mu^2-1). The maximum is
(sqrt(M)-sqrt(m))/(sqrt(M)+sqrt(m)), equivalently

    TV(p,q) <= tanh((max delta - min delta)/4).

No probability mass is assigned to a missing or future row. A common logit
shift cancels. The implementation evaluates neither L nor mu: it computes
the score-gap deltas after centering each arm separately, with a quarter-range
and extended precision to avoid exponentiating large scores. Centering
also prevents a huge common shift from numerically hiding a small original
gap. Unrepresentable intermediates reject rather than becoming a result.
This is an ordinary floating-point diagnostic evaluation of an exact
inequality, not outward-rounded verification of the last arithmetic ULP.
The caller still needs the independently verified trace/identity binding:
checking row indices here cannot authenticate arbitrary supplied scores.

## One attention-coordinate bound

For original coordinate values v and reconstructed coordinates w,

    |E_q[w] - E_p[v]| <= max_i |w_i-v_i| + (max v-min v)*TV(p,q).

Split the difference into E_q[w-v] and (E_q-E_p)[v]. For the latter,
subtract min(v), since the signed weights sum to zero; the positive and
negative parts each have mass TV and the shifted v is in [0,max(v)-min(v)].
This also covers constant native values even if weights shift. The range
here is for native V, not for K or reconstructed V.

Sharp two-row fixture: p=(2/3,1/3), delta=(-ln2,+ln2), q=(1/3,2/3), and
v=(0,3). The TV bound is 1/3 and the coordinate difference is exactly 1.
Adding +0.25 to each reconstructed V coordinate makes the full bound and
measured coordinate shift both 1.25. The CPU regression also compares an
independent stable softmax implementation on three rows and multiple
scales, and checks extreme finite scores, common shifts, zero range,
nonfinite input, support/count/scale mismatch, and future or duplicate rows.

This proof is for softmax mixing of one coordinate only. It does not bound
changes from sparse support selection, approximate provenance, output
projections, residual/gating paths, or any full-model quality metric.
No active bank or device operation is used.
