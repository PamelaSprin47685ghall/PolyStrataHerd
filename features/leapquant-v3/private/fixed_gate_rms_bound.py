"""Private host diagnostic: real-arithmetic envelope for one RMS group."""
import math


def bound(x, y, shared_multiplier, epsilon):
    """Return an FP64 evaluation of the envelope, not a GPU error certificate.

    Caller must first identify one native group and prove that the elementwise
    weights times SiLU gate are common to both arms.
    """
    if not len(x) or len(x) != len(y) or len(x) != len(shared_multiplier):
        raise ValueError("need one aligned nonempty RMS group")
    if not math.isfinite(epsilon) or epsilon <= 0 or not all(
        math.isfinite(v) for group in (x, y, shared_multiplier) for v in group
    ):
        raise ValueError("invalid RMS input")
    root_eps, root_d = math.sqrt(epsilon), math.sqrt(len(x))
    rx = math.hypot(root_eps, math.hypot(*x) / root_d)
    ry = math.hypot(root_eps, math.hypot(*y) / root_d)
    if not math.isfinite(rx) or not math.isfinite(ry):
        raise ValueError("denominator outside FP64 diagnostic domain")
    gain = max(map(abs, shared_multiplier)) / (math.sqrt(rx) * math.sqrt(ry))
    result = gain * math.hypot(*(a - b for a, b in zip(x, y)))
    if not math.isfinite(gain) or not math.isfinite(result):
        raise ValueError("envelope outside FP64 diagnostic domain")
    return {"r_x": rx, "r_y": ry, "evaluated_gain": gain, "evaluated_l2_envelope": result}
