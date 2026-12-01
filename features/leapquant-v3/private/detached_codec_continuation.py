"""Private CPU comparison of once-decoded p19 continuation versus exact import."""
import math
import struct

import native_frozen_gdn_transplant as stock

host = stock.host


def compare(frozen, raw, retained, exact_import, decoded_matrix, codec_import, *,
            retained_pin, exact_pin, decoded_pin, codec_pin):
    """Report differences only after both observed p19 imported planes match.

    Device/source provenance, complete child exit, binary digests, and the
    provenance of the decoded matrix must be independently checked by caller.
    """
    exact = stock.audit(frozen, raw, retained, exact_import,
                        retained_pin=retained_pin, transplant_pin=exact_pin)
    if not exact["exact"]:
        raise ValueError("full-precision detached control is not byte-exact")
    for arr, length, pin, label in (
        (decoded_matrix, stock.MATRIX, decoded_pin, "decoded B.s"),
        (codec_import, len(exact_import), codec_pin, "codec import/output"),
    ):
        host.validate_bytes(arr, length, label)
        if host.io.sha(arr) != pin:
            raise ValueError(f"{label} does not match independently observed digest")
    p, s = stock.PAST, stock.PAIR
    if codec_import[:p] != exact_import[:p]:
        raise ValueError("codec import changed p19 B.past")
    if codec_import[p:s] != decoded_matrix:
        raise ValueError("codec imported B.s does not match decoded plane")
    if codec_import[s:s+p] != exact_import[s:s+p]:
        raise ValueError("codec terminal B.past is not the exact causal plane")

    def measured(a, b):
        result = host.diff(a, b)
        errors = ((x-y)**2 for (x,), (y,) in zip(
            struct.iter_unpack("<f", a), struct.iter_unpack("<f", b)))
        return result | {"rms": math.sqrt(math.fsum(errors)/(len(a)//4))}

    output = measured(exact_import[2*s:], codec_import[2*s:])
    j = output["first_f32"]
    return {
        "scope": "one frozen stock layer; independent detached decoded p19 B.s",
        "p19_B_past_sha256": host.io.sha(codec_import[:p]),
        "p19_B_s": measured(exact_import[p:s], decoded_matrix),
        "p57_B_past_sha256": host.io.sha(codec_import[s:s+p]),
        "p57_B_s": measured(exact_import[s+p:2*s], codec_import[s+p:2*s]),
        "post_rms_silu_pre_wo": output,
        "continuation_window": [stock.PREFIX_END, stock.END],
        "first_changed_readout": None if j is None else [
            stock.PREFIX_END+j//host.READOUT_WIDTH, j%host.READOUT_WIDTH],
        "quality_gate_applied": False,
    }
