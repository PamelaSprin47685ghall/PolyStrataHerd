#!/usr/bin/env python3
"""Capture a passive, reproducible PolyStrataHerd baseline without running the engine."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import struct
import subprocess

SAFE_ARGS = {
    "--max-context", "--batch", "--kv", "--vram-reserve-mib",
    "--expert-gpu-reserve-mib", "--lookup", "--prompt-batch", "--threads",
    "--window", "--conversation-cache-mib",
}
SAFE_SWITCHES = {"--no-graphs", "--no-draft"}
CMAKE_KEYS = {
    "CMAKE_BUILD_TYPE", "CMAKE_CXX_COMPILER", "CMAKE_HIP_ARCHITECTURES",
    "CMAKE_HIP_COMPILER", "HERD_FEATURES", "HERD_BUILD_TESTS",
    "STRATA_ENABLE_HIP", "STRATA_BUILD_POLY", "STRATA_BUILD_TESTS",
}
SHAPES = {
    "block_count", "context_length", "embedding_length", "expert_count",
    "expert_used_count", "expert_shared_count", "attention.head_count",
    "attention.head_count_kv", "attention.key_length", "attention.value_length",
    "rope.dimension_count", "rope.dimension_sections", "rope.freq_base", "ssm.conv_kernel",
    "ssm.state_size", "ssm.group_count", "ssm.inner_size", "ssm.time_step_rank",
}
FORMATS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i",
           6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def capture(argv: list[str]) -> str:
    return subprocess.run(argv, check=True, text=True, capture_output=True,
                          timeout=15, env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"}).stdout.strip()


def git_identity(root: Path) -> dict:
    def git(path: Path, *args: str) -> str:
        return capture(["git", "-C", str(path), *args])
    if Path(git(root, "rev-parse", "--show-toplevel")).resolve() != root:
        raise ValueError("root must be the project's Git top-level directory")
    pin = git(root, "ls-tree", "HEAD", "--", "third_party/upstream").split()
    if len(pin) != 4 or pin[:2] != ["160000", "commit"]:
        raise ValueError("HEAD does not pin third_party/upstream as a submodule")
    data = {"root_commit": git(root, "rev-parse", "HEAD"),
            "root_clean": not git(root, "status", "--porcelain=v1"),
            "pinned_upstream_commit": pin[2]}
    upstream = root / "third_party" / "upstream"
    try:
        if Path(git(upstream, "rev-parse", "--show-toplevel")).resolve() != upstream.resolve():
            raise ValueError("submodule is not checked out")
        head = git(upstream, "rev-parse", "HEAD")
        data["upstream"] = {"status": "matches_pin" if head == pin[2] else "pin_mismatch",
                            "head": head, "clean": not git(upstream, "status", "--porcelain=v1")}
    except (ValueError, OSError, subprocess.SubprocessError):
        data["upstream"] = {"status": "unavailable"}
    return data


def artifact(path: Path, digest: bool = True) -> dict:
    if not path.is_file():
        return {"name": path.name, "status": "missing"}
    data = {"name": path.name, "status": "ok", "size_bytes": path.stat().st_size, "sha256": None}
    if digest:
        def identity(s):
            return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns
        with path.open("rb") as f:
            before = os.fstat(f.fileno())
            data["sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
            if identity(before) != identity(os.fstat(f.fileno())) or identity(before) != identity(path.stat()):
                raise ValueError("file changed while hashing")
            data["size_bytes"] = before.st_size
    return data


def gguf_geometry(path: Path) -> dict:
    """Read bounded little-endian V2/V3 header and tensor directory, not weights."""
    with path.open("rb") as f:
        size = os.fstat(f.fileno()).st_size

        def read(n):
            value = f.read(n)
            if len(value) != n:
                raise ValueError("truncated GGUF metadata")
            return value

        def scalar(fmt):
            return struct.unpack("<" + fmt, read(struct.calcsize("<" + fmt)))[0]

        def skip(n):
            if n < 0 or n > size - f.tell():
                raise ValueError("GGUF metadata extends beyond file")
            f.seek(n, 1)

        def string(retain):
            n = scalar("Q")
            if not retain:
                skip(n)
                return None
            if n > 65536:
                raise ValueError("oversized GGUF metadata string")
            return read(n).decode("utf-8")

        if read(4) != b"GGUF":
            raise ValueError("not a little-endian GGUF")
        version = scalar("I")
        if version not in (2, 3):
            raise ValueError("unsupported GGUF version")
        tensors, keys = scalar("Q"), scalar("Q")
        if keys > min(100_000, (size - f.tell()) // 12):
            raise ValueError("invalid GGUF metadata count")
        fields, seen = {}, set()
        for _ in range(keys):
            key = string(True)
            if key in seen:
                raise ValueError("duplicate GGUF metadata key")
            seen.add(key)
            ns, _, suffix = key.partition(".")
            vocab = key == "tokenizer.ggml.tokens"
            arch = key == "general.architecture"
            shape = ns in ("qwen35moe", "qwen35") and suffix in SHAPES
            sections = shape and suffix == "rope.dimension_sections"
            retain = vocab or arch or shape
            kind = scalar("I")
            value = None
            if kind in FORMATS:
                fmt = FORMATS[kind]
                if retain:
                    value = scalar(fmt)
                else:
                    skip(struct.calcsize("<" + fmt))
            elif kind == 8:
                value = string(retain)
            elif kind == 9:
                subtype, entries = scalar("I"), scalar("Q")
                if subtype in FORMATS:
                    if sections:
                        if not 3 <= entries <= 4 or subtype not in (0, 1, 2, 3, 4, 5, 10, 11):
                            raise ValueError("invalid RoPE sections")
                        value = [scalar(FORMATS[subtype]) for _ in range(entries)]
                    else:
                        skip(entries * struct.calcsize("<" + FORMATS[subtype]))
                elif subtype == 8:
                    if entries > min(2_000_000, (size - f.tell()) // 8):
                        raise ValueError("invalid GGUF string-array length")
                    for _ in range(entries):
                        string(False)
                else:
                    raise ValueError("unsupported GGUF array type")
                if vocab and subtype == 8:
                    value = {"entries": entries}
            else:
                raise ValueError("unsupported GGUF metadata type")
            if vocab and not isinstance(value, dict):
                raise ValueError("invalid vocabulary metadata array")
            if arch and (not isinstance(value, str) or not re.fullmatch(r"[a-z0-9_-]{1,64}", value)):
                raise ValueError("invalid architecture metadata")
            if sections and (not isinstance(value, list) or any(n < 0 for n in value) or not sum(value)):
                raise ValueError("invalid RoPE sections")
            if shape and not sections and type(value) not in {int, float}:
                raise ValueError("invalid geometry scalar")
            if retain:
                fields[key] = value
        if tensors > min(100_000, (size - f.tell()) // 24):
            raise ValueError("invalid GGUF tensor count")
        layer_markers: dict[int, set[str]] = {}
        tensor_names: set[str] = set()
        type_counts: dict[int, int] = {}
        for _ in range(tensors):
            name, rank = string(True), scalar("I")
            if name in tensor_names or not 1 <= rank <= 4:
                raise ValueError("invalid tensor directory")
            tensor_names.add(name)
            skip(rank * 8)
            dtype = scalar("I")
            skip(8)  # Tensor offset. Never follow it or read actual weights.
            type_counts[dtype] = type_counts.get(dtype, 0) + 1
            marker = re.fullmatch(r"blk\.(\d{1,6})\.(attn_qkv|attn_q|attn_k|attn_v)\.weight", name)
            if marker:
                layer_markers.setdefault(int(marker[1]), set()).add(marker[2])
        gdn, full, ambiguous = [], [], []
        architecture = fields.get("general.architecture")
        if architecture in ("qwen35", "qwen35moe"):
            layer_count = fields.get(f"{architecture}.block_count", 0)
            if not isinstance(layer_count, int) or not 0 <= layer_count <= 100_000:
                raise ValueError("invalid Qwen35 layer count")
            for layer in range(layer_count):
                markers = layer_markers.get(layer, set())
                if markers == {"attn_qkv"}:
                    gdn.append(layer)
                elif markers == {"attn_q", "attn_k", "attn_v"}:
                    full.append(layer)
                else:
                    ambiguous.append(layer)
        return {"version": version, "tensor_count": tensors, "fields": fields,
                "ggml_type_id_counts": type_counts,
                "qwen35_tensor_directory_layers": {"gdn": gdn, "full_attention": full,
                                                   "ambiguous_or_missing": ambiguous},
                "scope": "GGUF header and tensor names; no engine geometry validation"}


def selected_args(args: list[str]) -> dict:
    out = {}
    arg_iterator = iter(args)
    for arg in arg_iterator:
        k, sep, v = arg.partition("=")
        if k in SAFE_ARGS:
            v = v if sep else next(arg_iterator, "")
            validator = r"(?:fp16|f16|q4_0|q8_0|q4_1|q5_0|q5_1|bf16|auto)" if k == "--kv" else r"(?:auto|-?[0-9]{1,12})"
            if k in out or not re.fullmatch(validator, v):
                raise ValueError(f"unexpected or duplicate value for {k}")
            out[k] = v
        elif arg in SAFE_SWITCHES:
            out[arg] = True
        elif not sep and k == "--model":
            next(arg_iterator, None)
    return out


def tool_version(path: str | None) -> dict:
    if path is None:
        return {"status": "missing"}
    try:
        return {"status": "ok", "version": capture([path, "--version"]).splitlines()[0]}
    except (OSError, subprocess.SubprocessError, IndexError):
        return {"status": "unavailable"}


def cmake_values(path: Path) -> dict:
    if not path.is_file():
        return {"status": "missing"}
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        key = key.split(":", 1)[0]
        if sep and key in CMAKE_KEYS:
            out[key] = value
    return {"status": "ok", "values": out, "scope": "configure cache, not observed module activation"}


def host_sample() -> dict:
    cards = []
    for entry in sorted(Path("/sys/class/drm").glob("card*")):
        if not re.fullmatch(r"card[0-9]+", entry.name):
            continue
        device = entry / "device"
        data = {"card": entry.name}
        for key in ("vendor", "device", "revision", "mem_info_vram_total", "mem_info_vram_used",
                    "current_link_speed", "current_link_width"):
            try:
                data[key] = (device / key).read_text().strip()
            except OSError:
                pass
        try:
            data["driver"] = (device / "driver").resolve(strict=True).name
        except OSError:
            pass
        cards.append(data)
    ram = None
    try:
        value = re.search(r"^MemTotal:\s+(\d+) kB$", Path("/proc/meminfo").read_text(), re.M)
        ram = int(value[1]) * 1024 if value else None
    except OSError:
        pass
    return {"kernel": platform.release(), "machine": platform.machine(), "threads": os.cpu_count(),
            "ram_bytes": ram, "drm": cards, "kfd_rw": os.access("/dev/kfd", os.R_OK | os.W_OK),
            "scope": "passive sysfs snapshot; not device capability or inference evidence"}


def path_config(root: Path, override: Path | None, raw) -> Path:
    value = override if override is not None else raw
    if not isinstance(value, (str, Path)) or not value:
        raise ValueError("missing asset path in config")
    return (root / value).resolve()


def build_manifest(ns) -> dict:
    root = ns.root.resolve()
    git = git_identity(root)
    config = (root / ns.config).resolve()
    config_identity = artifact(config)
    contents = json.loads(config.read_text(encoding="utf-8"))
    if config_identity != artifact(config):
        raise ValueError("config changed while reading")
    if not isinstance(contents, dict):
        raise ValueError("expected an object as config")
    args = contents.get("args")
    if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
        raise ValueError("expected string array as config args")
    exe = path_config(root, ns.binary, contents.get("exe"))
    tokenizer = path_config(root, ns.tokenizer, contents.get("tokenizer"))
    paths = [a[8:] for a in args if a.startswith("--model=")]
    paths += [args[i + 1] for i, a in enumerate(args[:-1]) if a == "--model"]
    model_path = path_config(root, ns.model, paths[0] if len(paths) == 1 else None)
    model = artifact(model_path, ns.hash_gguf)
    if model["status"] == "ok":
        model["metadata"] = gguf_geometry(model_path)
    ck = (root / ns.cmake_cache).resolve() if ns.cmake_cache else exe.parent.parent / "CMakeCache.txt"
    hip = ns.rocm_root / "bin" / "hipcc"
    executables = {n: shutil.which(n) for n in ("cmake", "c++", "ninja", "hipcc")}
    if hip.is_file():
        executables["hipcc"] = str(hip)
    recognized = ("chat_template.jinja", "merges.txt", "token_type.json", "tokenizer.json",
                  "tokenizer_config.json", "vocab.json", "added_tokens.json", "special_tokens_map.json")
    return {
        "schema": 1,
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "passive baseline evidence, not a benchmark or activation probe",
        "git": git,
        "config": config_identity,
        "binary": artifact(exe),
        "model": model,
        "tokenizer": {"present": tokenizer.is_dir(), "scope": "recognized files only",
                      "files": [artifact(tokenizer / n, ns.hash_tokenizer)
                                for n in recognized if (tokenizer / n).is_file()]},
        "cmake": cmake_values(ck),
        "host": host_sample(),
        "tools": {n: tool_version(exe_path) for n, exe_path in executables.items()},
        "profile": {"name": ns.profile, "modules": ns.modules, "tq_kv": ns.tq_kv,
                    "yarn_factor": ns.yarn_factor, "config_args": selected_args(args),
                    "scope": "explicit requested selection, not observed activation"},
    }


def validate_profile(ns):
    if ns.profile == "native":
        if (ns.modules, ns.tq_kv, ns.yarn_factor) != ("none", "none", "none"):
            raise ValueError("native profile requires modules=none, tq-kv=none, yarn-factor=none")
        return
    entries = ns.modules.split(",")
    required = {"turboquant-kv", "yarn-rope"}
    extra = {"stable-checkpoint", "resident-trim"}
    if (len(entries) != len(set(entries)) or not required <= set(entries) <= required | extra
            or (ns.tq_kv, ns.yarn_factor) != ("turbo4k3v", "2.0")):
        raise ValueError("turbo-yarn requires turboquant-kv,yarn-rope with optional checkpoint/trim, turbo4k3v and YaRN 2.0")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--config", type=Path, default=Path("configs/strata-sage-a1p5.json"))
    p.add_argument("--binary", type=Path, help="override config executable for a comparable profile")
    p.add_argument("--model", type=Path)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--cmake-cache", type=Path)
    p.add_argument("--rocm-root", type=Path, default=Path("/opt/rocm/core-10.2"))
    p.add_argument("--profile", choices=("native", "turbo-yarn"), required=True)
    p.add_argument("--modules", required=True, help="explicit complete list; not read from environment")
    p.add_argument("--tq-kv", choices=("none", "turbo4k3v"), required=True)
    p.add_argument("--yarn-factor", choices=("none", "2.0"), required=True)
    p.add_argument("--hash-gguf", action="store_true", help="read the full multi-GiB file")
    p.add_argument("--hash-tokenizer", action="store_true")
    ns = p.parse_args()
    try:
        validate_profile(ns)
        print(json.dumps(build_manifest(ns), indent=2, sort_keys=True, allow_nan=False))
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        p.exit(2, f"baseline capture failed: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
