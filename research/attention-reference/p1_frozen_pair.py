#!/usr/bin/env python3
"""Emit an offline plan for one frozen P1 episode. Does not launch or score either arm."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import sys

import p1_panel_manifest as panel

PLAN_SCHEMA = "herd-p1-frozen-pair-plan-v1"
MANIFEST_CAP = 2 * 1024 * 1024
PROFILE = "g64-native-reader"
# This is the one actual G64 owner route, not a Q8 or tensor-only replay.
OWNER_ENV = {
    "HERD_KV_P1_OWNER": "1",
    "HERD_KV_P1_Q8_V": "1",
    "HERD_KV_P1_FINE_K": "g64",
    "HERD_KV_P1_NATIVE_FINE": "1",
}


def signature(st):
    return {"device": st.st_dev, "inode": st.st_ino, "bytes": st.st_size,
            "mtime_ns": st.st_mtime_ns, "ctime_ns": st.st_ctime_ns, "mode": st.st_mode}


def read_bound(path, consume, *, executable=False):
    # Leave symlinks unexpanded: the later launcher must check this path
    # still identifies the verified artifact, not infer launch attestation.
    path = Path(os.path.abspath(path))
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NONBLOCK | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as f:
        st = os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"{path}: expected a regular file")
        if executable and not st.st_mode & (stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH):
            raise ValueError(f"{path}: executable has no execute permission")
        before = signature(st)
        payload = consume(f)
        if before != signature(os.fstat(f.fileno())) or before != signature(path.lstat()):
            raise ValueError(f"{path}: file identity changed during preflight")
    return payload, {"path": str(path), **before}


def open_manifest(path, expected_sha256):
    expected_sha256 = panel.digest_field(expected_sha256, "expected manifest SHA-256")
    raw, _ = read_bound(path, lambda f: f.read(MANIFEST_CAP + 1))
    if len(raw) > MANIFEST_CAP:
        raise ValueError("manifest exceeds 2 MiB admission bound")
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("manifest does not match separately frozen SHA-256")
    m = panel.decode(raw)
    if panel.canonical_bytes(m) != raw:
        raise ValueError("manifest is not exact canonical UTF-8 with one trailing LF")
    validation = panel.validate_manifest(m)
    if validation["manifest_sha256"] != expected_sha256:
        raise ValueError("manifest validator and consumed digest disagree")
    return m


def artifact(path, expected_sha256, label, *, executable=False):
    found, identity = read_bound(path, lambda stream: hashlib.file_digest(stream, "sha256").hexdigest(),
                                 executable=executable)
    if found != expected_sha256:
        raise ValueError(f"{label} SHA-256 does not match frozen manifest")
    return {"sha256": found, **identity}


def build_plan(manifest, expected_sha256, episode_id, exe, model):
    m = open_manifest(manifest, expected_sha256)
    panel.ident(episode_id, "episode ID")
    selected = next((episode for episode in m["episodes"] if episode["id"] == episode_id), None)
    if selected is None:
        raise ValueError("episode ID not in the frozen manifest")
    if m["arms"]["candidate"]["profile"] != PROFILE:
        raise ValueError(f"only the reviewed candidate profile {PROFILE!r} is supported")
    common = m["arms"]["common"]
    authorities = m["identities"]
    executable = artifact(exe, authorities["executable_sha256"], "executable", executable=True)
    model = artifact(model, authorities["model_sha256"], "model")
    # Recheck the first artifact after potentially spending minutes hashing the second.
    for item in (executable, model):
        if any(item[k] != v for k, v in signature(Path(item["path"]).lstat()).items()):
            raise ValueError(f"{item['path']}: identity changed before plan issuance")
    controlled = {"HERD_MODULES": "kv-p1-trace", "STRATA_GPU_EXPERTS": str(common["gpu_experts"])}
    pair = {k: selected[k] for k in ("prompt_ids", "forced_ids")}
    plan = {
        "schema": PLAN_SCHEMA, "status": "preflight-only",
        "suite_id": m["suite_id"], "manifest_sha256": expected_sha256,
        "episode_id": episode_id, "episode_sha256": panel.digest(selected),
        "band": selected["band"], "domain": selected["domain"],
        "teacher_forcing": pair, "teacher_forcing_sha256": panel.digest(pair),
        "selected_rows": selected["selected_rows"], "expected_rows": len(pair["forced_ids"]) + 1,
        "artifacts": {"executable": executable, "model": model},
        "expected_options": common,
        "declared_provenance": {"upstream_revision": authorities["upstream_revision"],
                                "overlay_revision": authorities["overlay_revision"],
                                "overlay_sha256": authorities["overlay_sha256"],
                                "tokenizer": m["tokenizer"]},
        "arms": {"control": {"owner": "native-q8", "engine_env": controlled},
                 "candidate": {"owner": "saw", "profile": PROFILE, "engine_env": controlled | OWNER_ENV}},
        "pending_attestation": [
            "per-launch artifact revalidation and exclusive GPU admission",
            "clean ambient engine environment and runtime options receipts",
            "actual expert count and equal placement fingerprint on both arms",
            "binding of expert profile digest, if declared, to actual placement",
            "ordered owner and full logits receipts with consumed digests",
        ],
    }
    return plan | {"plan_sha256": panel.digest(plan)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--episode", required=True)
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        plan = build_plan(args.manifest, args.expected_sha256, args.episode, args.exe, args.model)
        print(json.dumps(plan, ensure_ascii=False, sort_keys=True, allow_nan=False))
    except (OSError, ValueError) as exc:
        print(f"frozen pair preflight: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
