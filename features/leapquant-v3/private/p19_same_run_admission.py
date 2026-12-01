"""Fixed Leap same-run admission and offline comparison. No HIP launch API."""
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import stat
import subprocess

import fixed_input_host_driver as host
import projected_source_run as stock
import replay_receipt as io

H = Path.home() / ".cache/polystrataherd"
STAGE = H / "leap-p19-same-run-link.YYmumI"
PARSER = H / "leap-p19-host-parser.ZEojIB/parser"
PRIOR = H / "saw-actual-q51-bind.5UAqUp"
MODEL = Path.home() / "models/SAGE-A1P5-DERISKED-TRUE-RCO-13.8GiB.gguf"
MODEL_SHA = "6d1d51f92eb52b1c0b31353962810dc92384f9bce0051e681eca1464e7545f97"
MODEL_STAMP = (2050, 58329707, 14841232768, 1795656730628655274, 1795656757794997057)
MODEL_RAW_STAMP = (b"2050:58329707:14841232768:2026-11-26 09:32:10.628655274 +0800:"
                   b"2026-11-26 09:32:37.794997057 +0800\n")
PARSER_SHA = "874b051a1d40a139f2f3f6602e1dbdead9f89f7dce5d6e076888b3637dbc0b24"
IMAGE_SHA = "a880dfc859e7fb8045f7906a7a18c95543db5f1a74552351b677ccfe2e7664ec"
STAGE_SHA = "37950c6f5a034d2f4de55316fbd67f50e14b985c2b4fe8bca823eca92eedcc15"
PREFIX_SHA = "33e534cc01118457ee0a4fa646e3fffc7514b9ce7b0c3a8746adcde1c6d2581a"
WEIGHT_SHA = "2b255f994108979bc3624a2caf844299c1c74486e3bc3eb2a71903bbc1d1c795"
LINK_SHA = "7831640c24262554620431efae0d407073cd13a195f4ae036144886a2993db76"
ORIGINAL_POLICY = H / "private-leap-replay/projected-supervisor.kvWit7/projected_source_policy.json"
ORIGINAL_POLICY_SHA = "dadd41d67ffa2905f3da6c355739a7b865afaafaec4a4390ac65ddb083725128"
FNV = b"ae5cad4c13c114c5"
ENV = {"PATH": "/usr/bin:/bin", "LC_ALL": "C", "STRATA_GPU_EXPERTS": "9500", "HIP_VISIBLE_DEVICES": "0",
       "ROCM_PATH": "/opt/rocm/core-10.2", "LD_LIBRARY_PATH": "/opt/rocm/core-10.2/lib"}
STATIC_BYTES = 131840
PAST, MATRIX, ROW = 24576*4, 524288*4, 4096*4
PAIR, DYNAMIC = PAST+MATRIX, (8192+4096+32+32)*4
NATIVE = 2*PAIR+DYNAMIC+STATIC_BYTES+ROW
TOTAL = NATIVE+2*PAIR+ROW
DONE = (b"LEAP_P19_SAME_RUN_DONE prefix=0:19 singleton=19:20 model=external-fd static=4 candidate=exact "
        b"old_loan=held scope=private-host-dispatch active_engine=stock "
        b"counts=1147136,548864,552960")
PARSED = b"LEAP_P19_HOST_TOKEN_OK prefix=19 singleton=13 parser=native_cpu_only\n"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pinned(path, cap, digest):
    raw = io.whole(path, cap)
    require(io.sha(raw) == digest, f"wrong independent pin: {path.name}")
    return raw


def prior_model_proof():
    pinned(PRIOR / "sha256.txt", 4096, "875c2d034a99245c211092a0de7e083f62471b3506214230bf527f7595a15b36")
    pinned(PRIOR / "model-sha256.log", 1024, "3bdb00ce0c7c724c6b162fdbd0a45dec1a453d2af253e2b3f38ff112146916be")
    for name in ("model.before", "model.hashed", "model.after"):
        require(io.whole(PRIOR / name, 1024) == MODEL_RAW_STAMP, "old streamed model identity changed")
    policy = json.loads(pinned(ORIGINAL_POLICY, 4096, ORIGINAL_POLICY_SHA))
    require(policy["model_sha256"] == MODEL_SHA and policy["prefix_sha256"] == PREFIX_SHA and
            policy["profile"]["expert_fnv"].encode("ascii") == FNV and policy["profile"]["experts"] == 9500,
            "prior equivalent model/expert policy disagrees")


def exact_model(s):
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns) == MODEL_STAMP and (
        stat.S_ISREG(s.st_mode) and s.st_nlink == 1 and not s.st_mode & 0o022)


@dataclass(frozen=True)
class Scope:
    image: int
    model: int
    prefix: Path
    weights: Path
    prefix_dir: int
    weights_dir: int

    def command(self, output):
        """Caller owns actual GPU guard and external child wait/receipt."""
        return [f"/proc/self/fd/{self.image}", "--model-fd", str(self.model),
                "--prefix", str(self.prefix), "--static", str(self.weights), "--out", os.fspath(output)]

    @property
    def fds(self):
        return tuple(dict.fromkeys((self.image, self.model, self.prefix_dir, self.weights_dir)))


@contextmanager
def admit():
    """Open and verify the exact descriptors; **never** start the image."""
    prior_model_proof()
    pinned(STAGE / "SHA256SUMS", 4096, STAGE_SHA)
    stock.private_parent(STAGE)
    with ExitStack() as stack:
        exe, _ = stock.digest_open(stack, STAGE / "leap-p19-same-run", 128<<20, IMAGE_SHA, executable=True)
        prefix, _ = stock.digest_open(stack, STAGE / "prefix.csv", 4096, PREFIX_SHA)
        weights, _ = stock.digest_open(stack, STAGE / "static-weights.bin", STATIC_BYTES, WEIGHT_SHA)
        stock.digest_open(stack, STAGE / "link.json", 16384, LINK_SHA)
        # Never read model payload here. This exact live FD is inherited by
        # the child, not a filename reopened after a prior stat.
        model = stack.enter_context(io.stable_open(MODEL, MODEL_STAMP[2], exact=MODEL_STAMP[2]))
        require(exact_model(os.fstat(model.fileno())), "model descriptor differs from the independently streamed pin")
        watch = stock.BindMonitor(stack)
        bound_model, _ = stock.bind_path(stack, watch, MODEL, model)
        bound_prefix, pdir = stock.bind_path(stack, watch, STAGE / "prefix.csv", prefix)
        bound_weights, wdir = stock.bind_path(stack, watch, STAGE / "static-weights.bin", weights)
        yield Scope(exe.fileno(), model.fileno(), bound_prefix, bound_weights, pdir, wdir)
        require(exact_model(os.fstat(model.fileno())) and exact_model(bound_model.lstat()),
                "model descriptor or anchored basename changed during admission")
        watch.check()


def check_cpu_parser(scope):
    """Run only the independently pinned CPU-native parser, no model FD."""
    with ExitStack() as stack:
        parser, _ = stock.digest_open(stack, PARSER, 1<<20, PARSER_SHA, executable=True)
        result = subprocess.run([f"/proc/self/fd/{parser.fileno()}", str(scope.prefix)],
            pass_fds=(parser.fileno(), scope.prefix_dir), capture_output=True, timeout=10,
            env={"PATH":"/usr/bin:/bin","LC_ALL":"C"}, check=False)
        require(result.returncode==0 and result.stdout==PARSED and not result.stderr,
                "compiled native CPU parser refused the anchored prefix")
    return PARSED.decode("ascii").strip()


def check_receipt(bundle, byte_pin):
    """Read only already-collected files; independent runner supplies wait and pin."""
    bundle = Path(bundle)
    wait = json.loads(io.whole(bundle / "wait.json", 1024), object_pairs_hook=io.reject_duplicate_keys)
    require(type(wait) is dict and set(wait)=={"kind","code"} and wait["kind"]=="exited" and
            type(wait["code"]) is int and wait["code"]==0, "no confirmed successful child wait")
    stdout = io.whole(bundle / "native.stdout", 1<<20).splitlines()
    stderr = io.whole(bundle / "native.stderr", 1<<20).splitlines()
    require([line for line in stdout+stderr if line.startswith(b"LEAP_P19_")]==[DONE],
            "wrong terminal native marker")
    cache = [m.groups() for line in stdout+stderr
             if (m := re.fullmatch(rb"strata-poly: cache set (\d+) experts fnv ([0-9a-f]{16})", line))]
    require(cache==[(b"9500",FNV)], "actual expert placement does not match the independent FNV")
    raw = pinned(bundle / "actual.bin", TOTAL, byte_pin)
    host.validate_bytes(raw,TOTAL,"private p19 same-run artifact")
    native, imported, terminal = raw[:NATIVE], raw[NATIVE:NATIVE+PAIR], raw[NATIVE+PAIR:]
    at = PAIR+DYNAMIC
    tip = at+STATIC_BYTES
    require(io.sha(native[at:tip])==WEIGHT_SHA, "live native static weights disagree with pinned model")
    require(imported==native[:PAIR] and terminal==native[tip:], "candidate differs from same-schedule native control")
    old_past, proj, new_past = native[:PAST],native[PAIR:PAIR+8192*4],terminal[:PAST]
    require(all(new_past[12*i:12*i+12]==old_past[12*i+4:12*i+12]+proj[4*i:4*i+4]
                for i in range(8192)), "p20 B.past does not causally shift and append the actual row")
    return {"scope":"same-run-private-host-dispatch", "candidate_exact":True, "past_causal":True,
            "full_serving":False, "expert_fnv":FNV.decode(), "row_sha256":io.sha(terminal[-ROW:])}


if __name__ == "__main__":
    with admit() as scope:
        print(check_cpu_parser(scope))
    print("LEAP_P19_ADMISSION_READY image_and_shapes=pinned model_body_reads=0 hip_launches=0")
