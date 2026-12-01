"""Private host comparator for a future detached full-precision transplant."""
import native_frozen_gdn_bytes as retained_replay

host = retained_replay.host
PAST, MATRIX = host.PAST_BYTES, host.MATRIX_BYTES
PAIR = PAST + MATRIX
ROW = 4 * host.READOUT_WIDTH
PREFIX_END, END = 19, 57


def audit(frozen, raw, retained, transplanted, *, retained_pin, transplant_pin):
    """Compare independently pinned output bytes, not producer ownership.

    The caller must independently attest the fresh device allocation, stream,
    exact H2D from the p19 source and D2H readback before any continuation,
    externally checked process completion, and observed data-file pins.
    """
    expected = (
        (retained, 3 * PAIR + 2 * END * ROW, retained_pin, "retained"),
        (transplanted, 2 * PAIR + (END - PREFIX_END) * ROW, transplant_pin, "transplant"),
    )
    for data, size, pin, name in expected:
        if type(data) is not bytes or len(data) != size or host.io.sha(data) != pin:
            raise ValueError(f"{name}: wrong complete independently pinned output")
    control = retained_replay.compare(frozen, raw, retained)
    if not control["exact"]:
        raise ValueError("retained continuation is not an exact qualified control")
    host.validate_bytes(transplanted, expected[1][1], "transplant output")
    p19 = PAIR + END * ROW
    source = retained[p19 : p19 + PAIR]
    if transplanted[:PAST] != source[:PAST]:
        raise ValueError("B.past imported-start readback differs from p19")
    if transplanted[PAST:PAIR] != source[PAST:PAIR]:
        raise ValueError("B.s imported-start readback differs from p19")
    resumed = transplanted[PAIR:]
    if resumed[:PAST] != host.past_plane(raw["proj"], END):
        raise ValueError("B.past transplanted terminal state is not causal")
    reference = retained[-len(resumed):]
    measurements = {
        "B.past": host.diff(reference[:PAST], resumed[:PAST]),
        "B.s": host.diff(reference[PAST:PAIR], resumed[PAST:PAIR]),
        retained_replay.OBSERVABLE: host.diff(reference[PAIR:], resumed[PAIR:]),
    }
    i = measurements[retained_replay.OBSERVABLE]["first_f32"]
    return {
        "exact": all(x["exact"] for x in measurements.values()),
        "window": [PREFIX_END, END],
        "start_readback_sha256": [host.io.sha(source[:PAST]), host.io.sha(source[PAST:PAIR])],
        "first_readout_row": None if i is None else PREFIX_END + i // host.READOUT_WIDTH,
        "first_readout_channel": None if i is None else i % host.READOUT_WIDTH,
        "observed": measurements,
    }
