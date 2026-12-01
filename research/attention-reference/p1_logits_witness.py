#!/usr/bin/env python3
"""Pair private P1 logits runs, certify exact teacher-forcing, then apply the quality gate."""
import argparse
import array
import hashlib
import json
import math
import os
import re
import resource
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path

LAYERS = tuple(range(3, 40, 4))
VOCAB = 248320
CAP = 128
PLANNED_FORCED = 32
VRAM_IDLE_LIMIT = 512 << 20
DEFAULT_SENSOR = Path('/sys/class/drm/card1/device/mem_info_vram_used')
MARKER = re.compile(r"P1_OWNER_(WRITE|READ) layer=([0-9]+) pos=([0-9]+) rows=([0-9]+)")
NATIVE_FINE = re.compile(r"P1_NATIVE_FINE layer=([0-9]+) pos=([0-9]+) rows=([0-9]+) route=(short|staged)")
TENSOR = re.compile(r"P1_TENSOR_NATIVE layer=([0-9]+) pos=([0-9]+) rows=([0-9]+) "
                    r"route=(short|staged) elements=([0-9]+) same=([0-9]+) max=([^ ]+) rms=([^ ]+)")
DENSE_K = re.compile(
    r"P1_TENSOR_DENSE_K layer=([0-9]+) pos=([0-9]+) rows=([0-9]+) "
    r"route=(short|staged) elements=([0-9]+) native_same=([0-9]+) native_max=([^ ]+) native_rms=([^ ]+) "
    r"key_same=([0-9]+) key_max=([^ ]+) key_rms=([^ ]+)")
SUMMARY = re.compile(r"vocab=([0-9]+) samples=([0-9]+) output=(.+)")
LIMITS = {"mean_kl_max": 0.01, "max_kl_max": 0.1, "top1_min": 0.95}
COMPARATOR = Path(__file__).resolve().parents[2] / "features/turboquant-kv/tests/compare_logits.py"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identity(path):
    st = path.stat()
    return {"path": str(path), "device": st.st_dev, "inode": st.st_ino, "bytes": st.st_size,
            "mtime_ns": st.st_mtime_ns, "ctime_ns": st.st_ctime_ns}


def pairs_no_duplicates(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicated JSON field: {key}")
        obj[key] = value
    return obj


def decode_json(text):
    return json.loads(text, object_pairs_hook=pairs_no_duplicates)


def tokens(text, vocab):
    obj = decode_json(text)
    if not isinstance(obj, dict) or set(obj) != {"prompt_ids", "forced_ids"}:
        raise ValueError("frozen IDs JSON must have exactly prompt_ids and forced_ids")
    for key, ids in obj.items():
        if not isinstance(ids, list) or not ids or any(type(x) is not int or not 0 <= x < vocab for x in ids):
            raise ValueError(f"{key} must be a nonempty list of integer IDs in [0, {vocab})")
    if sum(map(len, obj.values())) > CAP:
        raise ValueError(f"prompt plus forced tokens exceed cap {CAP}")
    return obj


def expected_owner_spans(prompt_count, forced_count):
    """Exact single-shot private driver footprint, ordered by eval and layer."""
    if not 2 <= prompt_count or not 1 <= forced_count or prompt_count + forced_count > CAP:
        raise ValueError("invalid teacher-forcing plan")
    # max_context and prompt_batch are both 128 in the private driver.
    # The final prompt token has its own call to produce the first logit row.
    end = prompt_count + forced_count
    calls = [(0, prompt_count - 1), *((pos, 1) for pos in range(prompt_count - 1, end))]
    return [(layer, pos, count) for pos, count in calls for layer in LAYERS]


def owner_log(lines, enabled, prompt_count, forced_count):
    # Reject alternate prompt chunking, mixed writes, skipped final-prompt
    # singleton, reordered layers, duplicates and omissions. In particular,
    # p=32 must use 31/1 rows, not a single 32-row staged kernel call.
    footprint = expected_owner_spans(prompt_count, forced_count) if enabled else []
    expected = [f"P1_OWNER_{op} layer={layer} pos={pos} rows={count}"
                for layer, pos, count in footprint for op in ("WRITE", "READ")]
    actual = [line for line in lines if line.startswith("P1_OWNER_")]
    for index, seen in enumerate(actual):
        if index >= len(expected) or seen != expected[index]:
            want = expected[index] if index < len(expected) else "no additional owner markers"
            raise ValueError(f"owner span does not match the teacher-forcing plan: {seen!r}; expected {want!r}")
    if len(actual) != len(expected):
        raise ValueError(f"incomplete owner coverage: {len(actual)} of {len(expected)} required markers")
    total = prompt_count + forced_count if enabled else 0
    return {"writes": len(footprint), "reads": len(footprint), "rows_by_layer": dict.fromkeys(LAYERS, total)}


def tensor_log(stderr, active):
    lines = stderr.read_text(errors="replace").splitlines()
    spans, records = [], []
    for line in lines:
        if line.startswith("P1_OWNER_READ"):
            marker = MARKER.fullmatch(line)
            if marker:
                spans.append(tuple(map(int, marker.groups()[1:])))
        if not line.startswith("P1_TENSOR_NATIVE"):
            continue
        m = TENSOR.fullmatch(line)
        if not active or not m:
            raise ValueError("unexpected or malformed pre-gate tensor receipt")
        layer, pos, rows, route, els, same, maxabs, rms = m.groups()
        layer, pos, rows, els, same = map(int, (layer, pos, rows, els, same))
        maxabs, rms = float(maxabs), float(rms)
        if (els != rows * 16 * 256 or not 0 <= same <= els or
                route != ("staged" if rows >= 32 else "short") or
                not math.isfinite(maxabs) or not math.isfinite(rms) or not 0 <= rms <= maxabs):
            raise ValueError("inconsistent pre-gate tensor receipt")
        records.append({"layer": layer, "pos": pos, "rows": rows, "route": route,
                        "elements": els, "bitwise_same": same, "max_abs": maxabs, "rms": rms})
    if not active:
        return None
    if not records or [(r["layer"], r["pos"], r["rows"]) for r in records] != spans:
        raise ValueError("incomplete or reordered pre-gate tensor coverage")
    return {"records": records, "max_abs": max(r["max_abs"] for r in records),
            "max_rms": max(r["rms"] for r in records), "elements": sum(r["elements"] for r in records),
            "bitwise_same": sum(r["bitwise_same"] for r in records)}


def dense_k_log(stderr, active):
    spans, records = [], []
    for line in stderr.read_text(errors="replace").splitlines():
        if line.startswith("P1_OWNER_READ"):
            marker = MARKER.fullmatch(line)
            if marker:
                spans.append(tuple(map(int, marker.groups()[1:])))
        if not line.startswith("P1_TENSOR_DENSE_K"):
            continue
        m = DENSE_K.fullmatch(line)
        if not active or not m:
            raise ValueError("unexpected or malformed dense K tensor receipt")
        layer, pos, rows = map(int, m.groups()[:3])
        route, els = m.group(4), int(m.group(5))
        if not rows or els != rows * 16 * 256 or route != ("staged" if rows >= 32 else "short"):
            raise ValueError("inconsistent dense K tensor span")
        comparison = {}
        for name, index in (("packed_vs_dense_q8", 6), ("dense_q8_vs_dense_g64", 9)):
            same = int(m.group(index))
            maxabs, rms = map(float, m.groups()[index:index+2])
            if (not 0 <= same <= els or not math.isfinite(maxabs) or not math.isfinite(rms)
                    or not 0 <= rms <= maxabs or (same == els and maxabs != 0)):
                raise ValueError("inconsistent dense K tensor metrics")
            comparison[name] = {"bitwise_same": same, "max_abs": maxabs, "rms": rms}
        records.append({"layer": layer, "pos": pos, "rows": rows, "route": route,
                        "elements": els, **comparison})
    if not active:
        return None
    if not records or [(r["layer"], r["pos"], r["rows"]) for r in records] != spans:
        raise ValueError("incomplete or reordered dense K tensor coverage")
    return records


def fine_native_log(stderr, active):
    spans, records = [], []
    for line in stderr.read_text(errors="replace").splitlines():
        if line.startswith("P1_OWNER_READ"):
            marker = MARKER.fullmatch(line)
            if marker:
                spans.append(tuple(map(int, marker.groups()[1:])))
        if not line.startswith("P1_NATIVE_FINE"):
            continue
        m = NATIVE_FINE.fullmatch(line)
        if not active or not m:
            raise ValueError("unexpected or malformed native fine-K receipt")
        layer, pos, rows = map(int,m.groups()[:3])
        route = m.group(4)
        if route != ("staged" if rows >= 32 else "short"):
            raise ValueError("native fine-K route disagrees with actual span")
        records.append((layer,pos,rows))
    if active and (not records or records != spans):
        raise ValueError("incomplete or reordered native fine-K coverage")
    return len(records)


def check_arm(stdout, stderr, out, frozen, vocab, enabled):
    lines = stdout.read_text(errors="replace").splitlines()
    ids_lines = [line.removeprefix("P1_INPUT ") for line in lines if line.startswith("P1_INPUT ")]
    if len(ids_lines) != 1:
        raise ValueError("expected exactly one P1_INPUT receipt")
    fields = decode_json(ids_lines[0])
    if not isinstance(fields, dict) or type(fields.get("batch")) is not int or fields.pop("batch") != 0:
        raise ValueError("receipt does not attest batch=0")
    if tokens(json.dumps(fields), vocab) != frozen:
        raise ValueError("driver IDs do not match the frozen prompt and forced IDs")
    samples = len(frozen["forced_ids"]) + 1
    summaries = [SUMMARY.fullmatch(line) for line in lines if line.startswith("vocab=")]
    if (len(summaries) != 1 or not summaries[0]
            or summaries[0].groups() != (str(vocab), str(samples), str(out))):
        raise ValueError("missing or mismatched driver vocab/samples/output summary")
    nbytes = samples * vocab * 4
    if not out.is_file() or out.stat().st_size != nbytes:
        raise ValueError(f"expected exactly {samples} full-vocabulary rows ({nbytes} bytes)")
    if any(line.startswith("P1_OWNER_") for line in lines):
        raise ValueError("driver must emit owner markers on stderr")
    markers = owner_log(stderr.read_text(errors="replace").splitlines(), enabled,
                        len(frozen["prompt_ids"]), len(frozen["forced_ids"]))
    return {"samples": samples, "vocab": vocab, "logits_bytes": nbytes,
            "logits_sha256": digest(out), "owner": markers}


def measure(reference, candidate, vocab, samples, *, expected_sha256):
    """Score exactly the paired rows whose consumed bytes match the receipts."""
    if array.array("f").itemsize != 4:
        raise ValueError("Python float array is not binary32")
    api = runpy.run_path(str(COMPARATOR))
    kls, row_matches = [], []
    ref_hash, cand_hash = hashlib.sha256(), hashlib.sha256()
    with reference.open("rb") as ref, candidate.open("rb") as cand:
        for i in range(samples):
            ref_row = api["read_row"](ref, vocab, reference, i)
            cand_row = api["read_row"](cand, vocab, candidate, i)
            ref_hash.update(memoryview(ref_row).cast("B"))
            cand_hash.update(memoryview(cand_row).cast("B"))
            kl, top_match = api["compare"](ref_row, cand_row)
            if not math.isfinite(kl):
                raise ValueError(f"non-finite KL at row {i}")
            kls.append(kl)
            row_matches.append(top_match)
        if ref.read(1) or cand.read(1):
            raise ValueError("logits file grew during comparison")
    for role, measured in (("control", ref_hash), ("candidate", cand_hash)):
        if measured.hexdigest() != expected_sha256[role]:
            raise ValueError(f"{role} consumed logits do not match the arm digest")
    matched = sum(row_matches)
    return {"samples": samples, "vocab": vocab, "row_kl": kls, "row_top1_match": row_matches,
            "mean_kl": math.fsum(kls) / samples, "max_kl": max(kls),
            "top1_matches": matched, "top1_fraction": matched / samples}


def publish_result(out, receipt):
    """Expose complete JSON atomically and refuse to replace a prior receipt.

    Sync the staged receipt and containing directory, not the model's
    separate artifact files. An interrupted run is not resumed in place.
    """
    final = out / "result.json"
    fd, temporary = tempfile.mkstemp(prefix=".result.", suffix=".tmp", dir=out)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(receipt, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        # Same-filesystem link is an atomic create-if-absent, unlike replace.
        os.link(temporary, final)
    finally:
        os.unlink(temporary)
    dir_fd = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def witness(exe, model, ids, out, timeout, *, vocab=VOCAB, forced_count=PLANNED_FORCED,
            sensor=None, rocm=None, rotate_v=False, q8_v=False, fine_k=False, q8_kv=False,
            q8_tensor=False, fine_native=False, dense_k_tensor=False):
    if dense_k_tensor and q8_tensor:
        raise ValueError("separate ablations are mutually exclusive")
    if fine_native:
        fine_k = True
    if q8_tensor or dense_k_tensor:
        q8_kv = True
    if fine_k and q8_kv:
        raise ValueError("separate ablations are mutually exclusive")
    if fine_k or q8_kv:
        q8_v = True
    if rotate_v and q8_v:
        raise ValueError("separate ablations are mutually exclusive")
    exe, model, ids = (Path(p).resolve() for p in (exe, model, ids))
    out = Path(out)
    # Resolve the parent, but do not follow an existing final symlink (even
    # a dangling one): mkdir is the exclusive reservation of this run.
    out = out.parent.resolve() / out.name
    frozen = tokens(ids.read_text(encoding="utf-8"), vocab)
    if len(frozen["forced_ids"]) != forced_count:
        raise ValueError(f"expected {forced_count} frozen teacher-forced tokens")
    exe_id, model_id = identity(exe), identity(model)
    exe_sha256 = digest(exe)
    out.mkdir(mode=0o700)  # Do not verify outputs left over from an earlier invocation.
    (out / "frozen_ids.json").write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")
    receipt = {"executable": exe_id, "executable_sha256": exe_sha256,
               "model": model_id, "frozen_ids_sha256": digest(out / "frozen_ids.json"),
               "frozen_ids": frozen, "limits": LIMITS, "arms": {}, "status": "invalid"}
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HERD_", "STRATA_"))}
    env["HERD_MODULES"] = "kv-p1-trace"
    receipt["strata_overrides"] = [key for key in env if key.startswith("STRATA_")]
    if rocm is not None:
        env.update(ROCM_PATH=str(rocm), LD_LIBRARY_PATH=str(rocm / "lib"), HIP_VISIBLE_DEVICES="0")
        receipt["gpu_env"] = {key: env[key] for key in ("ROCM_PATH", "LD_LIBRARY_PATH", "HIP_VISIBLE_DEVICES")}
    common = [str(exe), "--model", str(model),
              "--tokens", ",".join(map(str, frozen["prompt_ids"])),
              "--decode", ",".join(map(str, frozen["forced_ids"]))]
    try:
        for name in ("control", "candidate"):
            active = name == "candidate"
            myenv = env | ({"HERD_KV_P1_OWNER": "1"} if active else {})
            if active and rotate_v:
                myenv["HERD_KV_P1_ROTATE_V"] = "1"
            if active and q8_v:
                myenv["HERD_KV_P1_Q8_V"] = "1"
            if active and fine_k:
                myenv["HERD_KV_P1_FINE_K"] = "g64"
            if active and fine_native:
                myenv["HERD_KV_P1_NATIVE_FINE"] = "1"
            if active and q8_kv:
                myenv["HERD_KV_P1_Q8_K"] = "1"
            if active and q8_tensor:
                myenv["HERD_KV_P1_Q8_TENSOR"] = "1"
            if active and dense_k_tensor:
                myenv["HERD_KV_P1_DENSE_K_TENSOR"] = "1"
            owner_env = {k: v for k, v in myenv.items() if k.startswith("HERD_")}
            logit, stdout, stderr = (out / f"{name}.{suffix}" for suffix in ("bin", "stdout", "stderr"))
            arm = receipt["arms"][name] = {"argv": common + ["--out", str(logit)], "herd_env": owner_env}
            if sensor is not None:
                used = int(sensor.read_text().strip())
                arm["vram_used_before_bytes"] = used
                if not 0 <= used < VRAM_IDLE_LIMIT:
                    raise ValueError(f"{name}: expected idle GPU under {VRAM_IDLE_LIMIT} bytes, found {used}")
            with stdout.open("wb") as sout, stderr.open("wb") as serr:
                process = subprocess.run(arm["argv"], env=myenv, stdin=subprocess.DEVNULL,
                                         stdout=sout, stderr=serr, timeout=timeout, check=False)
            arm["exit_code"] = process.returncode
            if process.returncode:
                raise ValueError(f"{name} process exited {process.returncode}; see {stderr}")
            if identity(exe) != exe_id or identity(model) != model_id:
                raise ValueError(f"binary or model changed during {name}")
            arm.update(check_arm(stdout, stderr, logit, frozen, vocab, active))
            profile = [line for line in stderr.read_text(errors="replace").splitlines()
                       if line.startswith("P1_SAW_PROFILE")]
            expected_profile = (["P1_SAW_PROFILE q8_v=1 k_group=64 native_f16k=1"] if fine_native else
                                ["P1_SAW_PROFILE q8_kv=1 native_tensor=1"] if q8_tensor else
                                ["P1_SAW_PROFILE q8_kv=1 dense_k_tensor=1"] if dense_k_tensor else
                                ["P1_SAW_PROFILE q8_kv=1"] if q8_kv else
                                ["P1_SAW_PROFILE q8_v=1 k_group=64"] if fine_k else
                                ["P1_SAW_PROFILE q8_v=1"] if q8_v else
                                ["P1_SAW_PROFILE rotate_v=1"] if rotate_v else [])
            if not active:
                expected_profile = []
            legacy_plain = active and not (rotate_v or q8_v) and profile == ["P1_SAW_PROFILE rotate_v=0"]
            if profile != expected_profile and not legacy_plain:
                raise ValueError(f"{name}: unexpected SAW ablation profile: {profile}")
            arm["saw_profile"] = profile
            tensors = tensor_log(stderr, active and q8_tensor)
            if tensors is not None:
                arm["native_tensors"] = tensors
            dense_k = dense_k_log(stderr, active and dense_k_tensor)
            if dense_k is not None:
                arm["dense_k_tensors"] = dense_k
            native_spans = fine_native_log(stderr, active and fine_native)
            if native_spans:
                arm["native_fine_spans"] = native_spans
        if digest(exe) != exe_sha256:
            raise ValueError("executable digest changed during the paired run")
        metrics = receipt["metrics"] = measure(
            out / "control.bin", out / "candidate.bin", vocab, len(frozen["forced_ids"]) + 1,
            expected_sha256={name: arm["logits_sha256"] for name, arm in receipt["arms"].items()})
        for name, arm in receipt["arms"].items():
            if digest(out / f"{name}.bin") != arm["logits_sha256"]:
                raise ValueError(f"{name} logits changed during comparison")
        failed = []
        if metrics["mean_kl"] > LIMITS["mean_kl_max"]:
            failed.append("mean_kl")
        if metrics["max_kl"] > LIMITS["max_kl_max"]:
            failed.append("max_kl")
        if metrics["top1_fraction"] < LIMITS["top1_min"]:
            failed.append("top1")
        if q8_tensor or dense_k_tensor:
            receipt["native_replay_bitwise"] = (receipt["arms"]["control"]["logits_sha256"] ==
                                                 receipt["arms"]["candidate"]["logits_sha256"])
            if not receipt["native_replay_bitwise"]:
                failed.append("native_replay_bitwise")
        receipt["failed_limits"] = failed
        receipt["status"] = "fail" if failed else "pass"
    except (OSError, ValueError, OverflowError, subprocess.TimeoutExpired) as exc:
        receipt["error"] = str(exc)
    publish_result(out, receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("exe", "model", "ids", "out"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    parser.add_argument("--timeout", type=int, default=360, help="positive timeout in seconds per arm")
    parser.add_argument("--rocm", default=Path("/opt/rocm/core-10.2"), type=Path)
    parser.add_argument("--vram-sensor", default=DEFAULT_SENSOR, type=Path)
    ablations = parser.add_mutually_exclusive_group()
    ablations.add_argument("--rotate-v", action="store_true", help="compare separate SAW K+V rotation ablation")
    ablations.add_argument("--q8-v", action="store_true", help="compare SAW INT4 K with pinned native Q8 V")
    ablations.add_argument("--g64-q8-v", action="store_true", help="change only INT4 K scale group to 64, with Q8 V")
    ablations.add_argument("--q8-kv", action="store_true", help="same-format Q8 K/V diagnostic attention control")
    ablations.add_argument("--q8-tensor", action="store_true", help="compare both routes before gate; native drives replay")
    ablations.add_argument("--g64-native", action="store_true", help="decode G64 K to native FP16 before native attention")
    ablations.add_argument("--dense-k-tensor", action="store_true",
                           help="compare Q8 and G64 K using fixed inputs and one FP16-native reader")
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        result = witness(args.exe, args.model, args.ids, args.out, args.timeout,
                         sensor=args.vram_sensor, rocm=args.rocm, rotate_v=args.rotate_v, q8_v=args.q8_v, fine_k=args.g64_q8_v, q8_kv=args.q8_kv, q8_tensor=args.q8_tensor, fine_native=args.g64_native,
                         dense_k_tensor=args.dense_k_tensor)
    except (OSError, ValueError) as exc:
        print(f"p1_logits_witness: {exc}", file=sys.stderr)
        return 2
    print(f"{result['status'].upper()}: {args.out / 'result.json'}")
    if "error" in result:
        print(result["error"], file=sys.stderr)
    return {"pass": 0, "fail": 1, "invalid": 2}[result["status"]]


if __name__ == "__main__":
    sys.exit(main())
