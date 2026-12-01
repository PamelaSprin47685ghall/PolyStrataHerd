#!/usr/bin/env python3
"""Validate one exact private same-image SAW pair; never launches it."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import re
import stat

FIXTURE = "3dd080ef92f9c8a2964943e525e0e3614b8992a1c3102faed522805908358ba2"
MODEL = "/home/kunweiz/models/SAGE-A1P5-DERISKED-TRUE-RCO-13.8GiB.gguf"
MODEL_SHA = "6d1d51f92eb52b1c0b31353962810dc92384f9bce0051e681eca1464e7545f97"
MODEL_SIZE = 14841232768
BYTES = 33 * 248320 * 4
LAYERS = tuple(range(3, 40, 4))
SPANS = ((0, 0, 19), (1, 19, 20), *((2, i, i + 1) for i in range(20, 52)))
FNV_LINE = "strata-poly: cache set 9500 experts fnv ae5cad4c13c114c5"
STAT_KEYS = ("dev", "ino", "size", "mtime_s", "mtime_ns", "ctime_s", "ctime_ns")


def fields(line):
    xs = line.split()
    if not xs:
        raise ValueError("empty SAW record")
    values = {}
    for item in xs[1:]:
        key, eq, value = item.partition("=")
        if not eq or not key or not value or key in values:
            raise ValueError("missing or duplicate SAW receipt field")
        values[key] = value
    return xs[0], values


def exact(record, tag, wanted):
    if record != (tag, {k: str(v) for k, v in wanted.items()}):
        raise ValueError("SAW record differs from fixed plan: " + tag)


def parse(stdout, stderr, role):
    if role not in ("native", "observer"):
        raise ValueError("unknown role")
    records = list(map(fields, (line for line in stdout.splitlines() if line.startswith("SAW_PAIR"))))
    if (not records or any("SAW_PAIR" in line for line in stderr.splitlines()) or
            [line for line in stderr.splitlines() if line.startswith("strata-poly: cache set")] != [FNV_LINE]):
        raise ValueError("SAW missing profile/placement receipt")
    it = iter(records)
    def take():
        record = next(it, None)
        if record is None:
            raise ValueError("incomplete SAW receipt")
        return record

    tag, input_ = take()
    wanted = ({"role", "model", "model_sha_pin", "exe", "output", "output_dev", "output_ino"}
              | {f"{kind}_{field}" for kind in ("model", "exe") for field in STAT_KEYS})
    if (tag != "SAW_PAIR_INPUT" or set(input_) != wanted or input_["role"] != role or
            input_["model"] != MODEL or input_["model_sha_pin"] != MODEL_SHA or
            input_["model_size"] != str(MODEL_SIZE)):
        raise ValueError("SAW missing/mismatched input identity")
    for key in wanted - {"role", "model", "model_sha_pin", "exe", "output"}:
        if not re.fullmatch(r"[0-9]+", input_[key]):
            raise ValueError("SAW invalid stat identity")
    exact(take(), "SAW_PAIR_READY", dict(role=role, fixture=FIXTURE, context=128, max_rows=128,
          prompt_batch=128, batch=0, vocab=248320, window=1, kv_grow=1, kv_resident=0,
          graphs=0, draft=0, experts=9500, native_q8=1))
    for phase, first, accepted in SPANS:
        if role == "observer":
            for layer in LAYERS:
                exact(take(), "SAW_PAIR_LAYER", dict(first=first, accepted=accepted, layer=layer))
        exact(take(), "SAW_PAIR_SPAN", dict(role=role, phase=phase, first=first, accepted=accepted))
    exact(take(), "SAW_PAIR_DONE", dict(role=role, fixture=FIXTURE, pos=52, samples=33,
          bytes=BYTES, context=128, experts=9500, pristine=1 if role=="native" else 0))
    if next(it, None) is not None:
        raise ValueError("extra SAW records")
    return input_


def metadata(st):
    return (st.st_dev, st.st_ino, st.st_size, *divmod(st.st_mtime_ns, 1_000_000_000),
            *divmod(st.st_ctime_ns, 1_000_000_000))


def given(record, kind):
    return tuple(int(record[kind + "_" + field]) for field in STAT_KEYS)


def opened(path):
    return os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW), "rb")


def read_log(path):
    with opened(path) as f:
        if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
            raise ValueError("expected regular receipt log")
        raw = f.read((2 << 20) + 1)
        if len(raw) > (2 << 20):
            raise ValueError("oversized receipt log")
        return raw.decode("utf-8", errors="strict")


def stream_pair(native, observer, native_id, observer_id, size):
    digest = hashlib.sha256()
    with opened(native) as a, opened(observer) as b:
        stats = [os.fstat(x.fileno()) for x in (a, b)]
        original = tuple(metadata(st) for st in stats)
        if any(not stat.S_ISREG(st.st_mode) or st.st_size != size for st in stats):
            raise ValueError("SAW output length/file type invalid")
        af, bf = (identity[:2] for identity in original)
        if af == bf or af != native_id or bf != observer_id:
            raise ValueError("SAW paired outputs must be distinct exact receipt files")
        seen = 0
        while True:
            left, right = a.read(1 << 20), b.read(1 << 20)
            if left != right:
                raise ValueError("SAW native and observer bytes differ")
            if not left:
                break
            digest.update(left)
            seen += len(left)
        if seen != size or original != tuple(metadata(os.fstat(x.fileno())) for x in (a, b)):
            raise ValueError("SAW logits changed during comparison")
    return digest.hexdigest()


def verify(exe, sha, native_logs, observer_logs, native_rows, observer_rows):
    a = parse(*map(read_log, native_logs), "native")
    b = parse(*map(read_log, observer_logs), "observer")
    exe = exe.resolve(strict=True)
    if (a["exe"] != str(exe) or b["exe"] != str(exe) or given(a,"exe") != given(b,"exe")
            or given(a,"model") != given(b,"model")
            or a["output"] != str(native_rows) or b["output"] != str(observer_rows)):
        raise ValueError("SAW paired identities differ from supplied immutable paths")
    with opened(exe) as f:
        source = os.fstat(f.fileno())
        if (not stat.S_ISREG(source.st_mode) or metadata(source) != given(a,"exe") or
                not re.fullmatch(r"[0-9a-f]{64}", sha) or hashlib.file_digest(f,"sha256").hexdigest() != sha or
                metadata(os.fstat(f.fileno())) != metadata(source)):
            raise ValueError("SAW executable identity/hash mismatch")
    raw = stream_pair(native_rows, observer_rows,
                      (int(a["output_dev"]), int(a["output_ino"])),
                      (int(b["output_dev"]), int(b["output_ino"])), BYTES)
    return raw


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("exe", "native-stdout", "native-stderr", "observer-stdout", "observer-stderr", "native-rows", "observer-rows"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--exe-sha256", required=True)
    p.add_argument("--native-exit-file", type=Path, required=True)
    p.add_argument("--observer-exit-file", type=Path, required=True)
    a = p.parse_args()
    try:
        if any(read_log(path) != "0\n" for path in (a.native_exit_file, a.observer_exit_file)):
            raise ValueError("both process journals must record exact successful exits")
        sha = verify(a.exe,a.exe_sha256,(a.native_stdout,a.native_stderr),
                     (a.observer_stdout,a.observer_stderr),a.native_rows,a.observer_rows)
    except (OSError, ValueError) as error:
        p.exit(1, f"SAW matched receipt failed: {error}\n")
    print(f"SAW_SHORT_SAME_IMAGE_PARITY PASS bytes={BYTES} spans={len(SPANS)} "
          f"observer_layers={len(SPANS) * len(LAYERS)} logits_sha256={sha}")


if __name__ == "__main__":
    main()
