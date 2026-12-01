"""Strict post-run checker for the private q400 original-output pair."""
import argparse
import array
import hashlib
import math
from pathlib import Path

IDENTITY = {
    "experts": "9200", "fnv": "73f0fcdbcfa784f5",
    "prompt_sha": "fd6be47688cd2bc478717cc4b478a077811b76fceb30eeb0935aa20074aa0feb",
    "forced_sha": "320bca5b5be024f00c8abe4789e227867b2113aad61c83a7359f9ea132221707",
    "prompt_le32": "4ae58f04b19cd0836d5aeec1b6a49720b4a7c912a966cebc4d598cd9d68122c6",
    "forced_le32": "d98207304d087f0274c4566686c6bcc1d1226dda7997d58a6674e2e60db4471a",
}
SCOPE = {
    "layer": "3", "begin": "384", "rows": "128", "query": "400",
    "staged_exclusive": "512", "causal_exclusive": "401", "protected_start": "8096",
    "omitted_rows": "128", "forced_captures": "0",
}
SPANS = {"0:0:128,1:128:256,3:384:401,", "0:0:128,2:256:384,3:384:401,"}
DONE = {"pos": "8192", "samples": "33", "bytes": "32778240"}


def records(log, marker, expected):
    matches = []
    for line in log.splitlines():
        if line.startswith(marker + " "):
            fields = [s.split("=", 1) for s in line.split()[1:]]
            d = dict(fields)
            if len(fields) != len(d):
                raise ValueError(f"duplicate fields for {marker}")
            matches.append(d)
    if len(matches) != expected:
        raise ValueError(f"expected {expected} {marker} records")
    return matches


def verify_logs(observer, control):
    for log in (observer, control):
        if records(log, "BFLA_Q400_READY", 1)[0] != IDENTITY or records(log, "BFLA_Q400_DONE", 1)[0] != DONE:
            raise ValueError("identity, completion or sample count mismatch")
    records(control, "BFLA_Q400_OBS", 0)
    fields = records(observer, "BFLA_Q400_OBS", 1)[0]
    for name, value in SCOPE.items():
        if fields.pop(name) != value:
            raise ValueError(f"bad scope field {name}")
    if fields.pop("spans") not in SPANS:
        raise ValueError("not an exact canonical selected support")
    mass = fields.pop("omitted_mass").split(",")
    if len(mass) != 17 or mass[-1] or not all(0 < float(x) < 1 for x in mass[:-1]):
        raise ValueError("invalid positive omitted mass receipt")
    if fields.keys() != {"native_max_abs", "native_rms", "kept_max_abs", "kept_rms"} or not all(
        math.isfinite(float(x)) and float(x) >= 0 for x in fields.values()
    ):
        raise ValueError("invalid comparison receipt")


def verify_logits(observer, control):
    width = 248320 * 4
    if array.array("f").itemsize != 4:
        raise ValueError("expected 32-bit float parser")
    digest = hashlib.sha256()
    with observer.open("rb") as arm, control.open("rb") as reference:
        for _ in range(33):
            raw = arm.read(width)
            if len(raw) != width or raw != reference.read(width):
                raise ValueError("different full logits bytes")
            row = array.array("f")
            row.frombytes(raw)
            import sys
            if sys.byteorder != "little":
                row.byteswap()
            if not all(map(math.isfinite, row)):
                raise ValueError("nonfinite logits")
            digest.update(raw)
        if arm.read(1) or reference.read(1):
            raise ValueError("surplus logits bytes")
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    for key in ("observer-log", "control-log", "observer-output", "control-output"):
        parser.add_argument("--" + key, required=True, type=Path)
    for key in ("observer-exit", "control-exit"):
        parser.add_argument("--" + key, required=True, type=int)
    a = parser.parse_args()
    if a.observer_exit or a.control_exit:
        raise SystemExit("nonzero runner exit")
    if a.observer_output.samefile(a.control_output) or a.observer_log.samefile(a.control_log):
        raise SystemExit("expected independent arm files")
    verify_logs(a.observer_log.read_text(), a.control_log.read_text())
    print("BFLA_Q400_ORIGINAL_OUTPUT_PARITY", verify_logits(a.observer_output, a.control_output))


if __name__ == "__main__":
    main()
