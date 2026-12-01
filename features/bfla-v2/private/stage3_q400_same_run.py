"""Offline verifier for an independently pinned q400 policy and supervisor."""
import argparse
import hashlib
import hmac
import io
import json
import os
import re
import stat
from pathlib import Path

from stage3_q400_heads_v2 import check, object_unique
from stage3_q400_validate import IDENTITY, verify_logs, verify_logits

POLICY = "bfla-q400-sidecar-policy-v1"
RUNNER = "bfla-q400-sidecar-supervisor-v1"
SCENE = "q400-layer3-ordinary-causal-q8-shadow-only"
MAX_LOG = 1 << 20
LOGITS_BYTES = 32778240
ARTIFACTS = {
    "observer.log": MAX_LOG, "observer.logits.bin": LOGITS_BYTES,
    "observer.heads.json": 16384, "control.log": MAX_LOG,
    "control.logits.bin": LOGITS_BYTES,
}
INVENTORY = {"policy.json": 16384, "runner.json": 16384, **ARTIFACTS}
DIGEST = re.compile("[0-9a-f]{64}", re.ASCII)
RUN_ID = re.compile("[0-9a-f]{32}", re.ASCII)
PIN_FIELDS = (
    "model_sha256", "observer_image_sha256", "control_image_sha256",
    "model_descriptor_sha256", "effective_config_sha256", "link_runtime_sha256",
    "oracle_checker_sha256",
)
COMMON_OBSERVED = ("model_sha256", "model_descriptor_sha256", "effective_config_sha256",
                   "link_runtime_sha256")


def expected_observed(policy, arm):
    selected = f"{arm}_image_sha256"
    observed = {**{k: policy[k] for k in COMMON_OBSERVED}, "image_sha256": policy[selected],
                "gpu_pci": policy["gpu_pci"], "fixture": policy["fixture"]}
    if arm == "observer":
        observed["oracle_checker_sha256"] = policy["oracle_checker_sha256"]
    return observed


def sha(data):
    return hashlib.sha256(data).hexdigest()


def is_pin(x):
    return type(x) is str and DIGEST.fullmatch(x) is not None and x != "0" * 64


def pinned(data, expected, label):
    if not is_pin(expected) or not hmac.compare_digest(sha(data), expected):
        raise ValueError(f"wrong independently supplied {label} pin")


def stamp(s):
    return (s.st_dev, s.st_ino, s.st_mode, s.st_size, s.st_nlink, s.st_uid,
            s.st_mtime_ns, s.st_ctime_ns)


def _snapshot(root, inventory, held_directory=None):
    """Read one private exact inventory; hash and check these same bytes."""
    fd = (os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
          if held_directory is None else os.dup(held_directory))
    try:
        before = os.fstat(fd)
        if before.st_uid != os.getuid() or before.st_mode & 0o077:
            raise ValueError("need a private same-user bundle directory")
        if set(os.listdir(fd)) != set(inventory):
            raise ValueError("wrong exact bundle inventory")
        observed, identities, used = {}, {}, set()
        for name, limit in inventory.items():
            file = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
                           dir_fd=fd)
            with os.fdopen(file, "rb") as f:
                s = os.fstat(f.fileno())
                identity = (s.st_dev, s.st_ino)
                if (not stat.S_ISREG(s.st_mode) or s.st_nlink != 1 or identity in used
                        or s.st_uid != before.st_uid or s.st_mode & 0o022
                        or not 0 < s.st_size <= limit):
                    raise ValueError(f"unsafe or oversized member: {name}")
                used.add(identity)
                data = f.read(limit + 1)
                if len(data) != s.st_size or stamp(os.fstat(f.fileno())) != stamp(s):
                    raise ValueError(f"changed member: {name}")
                observed[name], identities[name] = data, stamp(s)
        if (set(os.listdir(fd)) != set(inventory)
                or stamp(os.fstat(fd)) != stamp(before)
                or stamp(os.stat(root, follow_symlinks=False)) != stamp(before)):
            raise ValueError("bundle directory changed")
        for name, expected in identities.items():
            if stamp(os.stat(name, dir_fd=fd, follow_symlinks=False)) != expected:
                raise ValueError(f"member changed or replaced: {name}")
        return observed
    finally:
        os.close(fd)


def snapshot(root):
    return _snapshot(root, INVENTORY)


def object_json(raw, keys, label):
    if not raw.isascii():
        raise ValueError(f"non-ASCII {label}")
    def refuse(value):
        raise ValueError(f"unsupported number in {label}: {value}")
    x = json.loads(raw, object_pairs_hook=object_unique, parse_constant=refuse, parse_float=refuse)
    if type(x) is not dict or set(x) != set(keys):
        raise ValueError(f"wrong exact {label} shape")
    return x


def nonce(x):
    return type(x) is str and RUN_ID.fullmatch(x) is not None and x != "0" * 32


def require_exit(obj, label):
    if (type(obj) is not dict or set(obj) != {"kind", "code"} or obj["kind"] != "exited"
            or type(obj["code"]) is not int or obj["code"] != 0):
        raise ValueError(f"{label} is not an attested successful process exit")


def checked_policy(raw, policy_pin):
    pinned(raw, policy_pin, "policy")
    policy = object_json(raw, {
        "schema", "scene", "fixture", "gpu_pci", "control", *PIN_FIELDS,
    }, "policy")
    if (policy["schema"] != POLICY or policy["scene"] != SCENE or policy["fixture"] != IDENTITY
            or policy["gpu_pci"] != "0000:07:00.0" or not all(is_pin(policy[k]) for k in PIN_FIELDS)):
        raise ValueError("unsupported scope, fixture or policy pins")
    policy_control = policy["control"]
    if policy_control != {"mode": "fresh"}:
        if (type(policy_control) is not dict or set(policy_control) != {
                "mode", "source_receipt_sha256", "log_sha256", "logits_sha256",
        } or policy_control["mode"] != "reused"
                or not all(is_pin(policy_control[x]) for x in (
                    "source_receipt_sha256", "log_sha256", "logits_sha256"))):
            raise ValueError("wrong archived-control policy")
    return policy


def bind(root, *, policy_pin, runner_pin):
    data = snapshot(root)
    policy = checked_policy(data["policy.json"], policy_pin)
    pinned(data["runner.json"], runner_pin, "supervisor")
    policy_control = policy["control"]
    runner = object_json(data["runner.json"], {
        "schema", "policy_sha256", "observer_run", "observer_wait", "observer_observed",
        "control", "files",
    }, "supervisor")
    if runner["schema"] != RUNNER or runner["policy_sha256"] != policy_pin or not nonce(runner["observer_run"]):
        raise ValueError("supervisor does not bind exact policy/observer run")
    if runner["observer_observed"] != expected_observed(policy, "observer"):
        raise ValueError("observed observer inputs differ from approved policy")
    require_exit(runner["observer_wait"], "observer wait")
    ctl = runner["control"]
    if policy_control["mode"] == "reused":
        if ctl != {"mode": "reused", "source_receipt_sha256": policy_control["source_receipt_sha256"]}:
            raise ValueError("control provenance mismatch")
        pinned(data["control.log"], policy_control["log_sha256"], "archived control log")
        pinned(data["control.logits.bin"], policy_control["logits_sha256"], "archived control logits")
    else:
        if (type(ctl) is not dict or set(ctl) != {"mode", "run", "wait", "observed"} or ctl["mode"] != "fresh"
                or not nonce(ctl["run"]) or ctl["run"] == runner["observer_run"]):
            raise ValueError("fresh control is not a distinct independently observed process")
        if ctl["observed"] != expected_observed(policy, "control"):
            raise ValueError("observed control inputs differ from approved policy")
        require_exit(ctl["wait"], "control wait")
    files = runner["files"]
    if type(files) is not dict or set(files) != set(ARTIFACTS):
        raise ValueError("wrong attested file inventory")
    for name in ARTIFACTS:
        fields = files[name]
        expected_origin = (runner["observer_run"] if name.startswith("observer.") else
                           ctl["run"] if ctl["mode"] == "fresh" else ctl["source_receipt_sha256"])
        if (type(fields) is not dict or set(fields) != {"origin", "bytes", "sha256"}
                or fields["origin"] != expected_origin or type(fields["bytes"]) is not int
                or fields["bytes"] != len(data[name])):
            raise ValueError(f"wrong artifact identity, length, or origin: {name}")
        pinned(data[name], fields["sha256"], name)
    return data


class Frozen:
    def __init__(self, data):
        self.data = data

    def open(self, mode):
        if mode != "rb":
            raise ValueError("read-only snapshot")
        return io.BytesIO(self.data)


def verify(root, *, policy_pin, runner_pin):
    data = bind(root, policy_pin=policy_pin, runner_pin=runner_pin)
    observer, control = (data[name].decode("ascii") for name in ("observer.log", "control.log"))
    verify_logs(observer, control)
    digest = verify_logits(Frozen(data["observer.logits.bin"]), Frozen(data["control.logits.bin"]))
    check(data["observer.heads.json"].decode("ascii"), observer)
    return digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle", type=Path)
    p.add_argument("--policy-sha256", required=True)
    p.add_argument("--supervisor-sha256", required=True)
    args = p.parse_args()
    try:
        print("BFLA_Q400_V2_BOUND_ORIGINAL_SHADOW_ONLY", verify(
            args.bundle, policy_pin=args.policy_sha256, runner_pin=args.supervisor_sha256))
    except (OSError, ValueError, KeyError, RecursionError) as e:
        p.exit(2, f"q400 V2 same-run rejected: {e}\n")


if __name__ == "__main__":
    main()
