"""Streaming parser for xiyou combined 512-token tick streams."""

from __future__ import annotations


def _parse_int(token: str, what: str) -> int:
    try:
        return int(token)
    except (ValueError, TypeError):
        raise ValueError(f"invalid {what}: {token!r}") from None


def slot_tps(times_ns) -> float:
    if len(times_ns) < 2:
        raise ValueError("slot_tps requires at least two timestamps")
    prev = times_ns[0]
    for cur in times_ns[1:]:
        if cur <= prev:
            raise ValueError("timestamps must be strictly increasing")
        prev = cur
    return (len(times_ns) - 1) * 1_000_000_000 / (times_ns[-1] - times_ns[0])


def parse_full512_ticks(ticks, warmup_generated=8, expected_n=512):
    if warmup_generated < 0 or expected_n < 1:
        raise ValueError("invalid expected token counts")

    done_counts = []
    solo_ids = []
    solo_times = []
    phase = "pre_warmup"  # pre_warmup -> solo -> bgen -> done
    pending = None
    slots_ids = [[], []]
    slots_times = [[], []]
    slot_started = [False, False]
    slot_closed = [False, False]

    for t, line in ticks:
        s = line.split()
        if not s:
            continue
        kind = s[0]

        if kind == "DONE":
            if len(s) < 2:
                raise ValueError(f"malformed DONE line: {line!r}")
            generated = _parse_int(s[1], "DONE generated")
            done_counts.append(generated)
            if len(done_counts) > 4:
                raise ValueError("too many DONE lines in combined stream")
            if phase == "pre_warmup":
                if generated != warmup_generated:
                    raise ValueError("warmup DONE generated mismatch")
                phase = "solo"
            elif phase == "solo":
                if generated != expected_n:
                    raise ValueError("solo DONE generated mismatch")
                if len(solo_ids) != expected_n:
                    raise ValueError("solo token count mismatch")
                phase = "bgen"
            elif phase == "bgen":
                if generated != 1:
                    raise ValueError("BGEN DONE generated must be 1")
            continue

        if kind == "T":
            if len(s) != 2:
                raise ValueError(f"malformed T line: {line!r}")
            tid = _parse_int(s[1], "T token")
            if phase == "solo":
                solo_ids.append(tid)
                solo_times.append(t)
            elif phase == "bgen":
                if pending is not None:
                    raise ValueError("second T arrived before BADM consumed pending")
                pending = (t, tid)
            elif phase == "pre_warmup":
                pass  # warmup tokens precede the first DONE and are not part of the result
            else:
                raise ValueError("T after both slots finished")
            continue

        if kind == "BADM":
            if len(s) != 3:
                raise ValueError(f"malformed BADM line: {line!r}")
            if phase != "bgen":
                raise ValueError("BADM outside BGEN phase")
            slot = _parse_int(s[1], "BADM slot")
            if slot not in (0, 1):
                raise ValueError(f"BADM slot out of range: {slot}")
            _parse_int(s[2], "BADM goes_on")
            if slot_started[slot] or slot_closed[slot]:
                raise ValueError(f"duplicate BADM for slot {slot}")
            if pending is None:
                raise ValueError("BADM without pending T")
            pt, pid = pending
            pending = None
            slots_ids[slot].append(pid)
            slots_times[slot].append(pt)
            slot_started[slot] = True
            continue

        if kind == "BT":
            if len(s) != 3:
                raise ValueError(f"malformed BT line: {line!r}")
            if phase != "bgen":
                raise ValueError("BT outside BGEN phase")
            slot = _parse_int(s[1], "BT slot")
            if slot not in (0, 1):
                raise ValueError(f"BT slot out of range: {slot}")
            tid = _parse_int(s[2], "BT token")
            if not slot_started[slot] or slot_closed[slot]:
                raise ValueError(f"BT for slot {slot} not open")
            slots_ids[slot].append(tid)
            slots_times[slot].append(t)
            continue

        if kind == "BDONE":
            if len(s) < 3:
                raise ValueError(f"malformed BDONE line: {line!r}")
            if phase != "bgen":
                raise ValueError("BDONE outside BGEN phase")
            slot = _parse_int(s[1], "BDONE slot")
            if slot not in (0, 1):
                raise ValueError(f"BDONE slot out of range: {slot}")
            produced = _parse_int(s[2], "BDONE produced")
            if not slot_started[slot] or slot_closed[slot]:
                raise ValueError(f"BDONE for slot {slot} not open")
            if produced != len(slots_ids[slot]):
                raise ValueError("BDONE produced count mismatch")
            slot_closed[slot] = True
            continue

        # Unknown line kinds are ignored.

    if phase == "pre_warmup":
        raise ValueError("missing warmup DONE")
    if phase == "solo":
        raise ValueError("missing solo DONE")
    if len(done_counts) != 4 or done_counts != [warmup_generated, expected_n, 1, 1]:
        raise ValueError("DONE generated sequence mismatch")
    if pending is not None:
        raise ValueError("unconsumed pending T at end of stream")
    if not (slot_closed[0] and slot_closed[1]):
        raise ValueError("missing BDONE for one or both slots")
    if len(slots_ids[0]) != expected_n or len(slots_ids[1]) != expected_n:
        raise ValueError("slot token count mismatch")

    return {
        "solo": {"ids": solo_ids, "times_ns": solo_times},
        "slots": [
            {"ids": slots_ids[0], "times_ns": slots_times[0]},
            {"ids": slots_ids[1], "times_ns": slots_times[1]},
        ],
        "complete_counts": [expected_n, expected_n, expected_n],
    }
