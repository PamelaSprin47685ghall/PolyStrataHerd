#!/usr/bin/env python3
"""Reconcile a pinned offline attempt ledger; never attest its source or score it."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import p1_panel_manifest as panel
from p1_frozen_pair import open_manifest, read_bound

SCHEMA = "herd-p1-attempt-ledger-v1"
POLICY = "first-verified-pair-v1"
VERIFIED = "pair-verified"
# Require external evidence that the dispatch ended; lack of result.json alone
# cannot distinguish a currently running attempt from a completed interruption.
RETRYABLE = {"admission-rejected", "child-failed", "terminated-incomplete", "invalid-receipt"}
ROLES = ("control", "candidate")
MAX_LEDGER = 4 * 1024 * 1024
ATTEMPT_FIELDS = {"ordinal", "attempt_number", "attempt_id", "episode_id", "episode_sha256",
                  "plan_sha256", "status", "evidence_sha256", "arms"}
ARM_FIELDS = {"arm_index", "role", "attempt_id", "episode_id", "evidence_sha256"}


def reconcile(manifest, manifest_pin, raw, ledger_pin):
    """Select the first verified result, regardless of whether its quality passed.

    The trusted intake must reserve dispatch identities before running,
    publish and preserve operational evidence separately, and externally
    anchor the *complete* ledger. Reconciliation verifies those declarations
    against the pins; it cannot spot an omitted dispatch or fabricated status.
    """
    manifest_pin = panel.digest_field(manifest_pin, "external manifest SHA-256")
    ledger_pin = panel.digest_field(ledger_pin, "external ledger SHA-256")
    if len(raw) > MAX_LEDGER or hashlib.sha256(raw).hexdigest() != ledger_pin:
        raise ValueError("attempt ledger differs from the external pin or exceeds the size limit")
    ledger = panel.decode(raw)
    if panel.canonical_bytes(ledger) != raw:
        raise ValueError("attempt ledger is not canonical")
    if panel.validate_manifest(manifest)["manifest_sha256"] != manifest_pin:
        raise ValueError("manifest does not match its external pin")
    panel.obj(ledger, {"schema", "policy", "manifest_sha256", "attempts"}, "attempt ledger")
    if (ledger["schema"], ledger["policy"], ledger["manifest_sha256"]) != (SCHEMA, POLICY, manifest_pin):
        raise ValueError("attempt ledger schema, policy or manifest does not match")
    if type(ledger["attempts"]) is not list:
        raise ValueError("attempts must be a list")
    episode_digests = {e["id"]: panel.digest(e) for e in manifest["episodes"]}
    seen_ids, selected, counters, plans, failures = set(), {}, {}, {}, []

    for i, a in enumerate(ledger["attempts"]):
        label = f"attempts[{i}]"
        panel.obj(a, ATTEMPT_FIELDS, label)
        ident = panel.ident(a["attempt_id"], label + ".attempt_id")
        episode = panel.ident(a["episode_id"], label + ".episode_id")
        if ident in seen_ids:
            raise ValueError(f"{label}: duplicate attempt ID")
        seen_ids.add(ident)
        if episode not in episode_digests or a["episode_sha256"] != episode_digests[episode]:
            raise ValueError(f"{label}: unknown or relabeled episode")
        if panel.integer(a["ordinal"], label + ".ordinal") != i:
            raise ValueError(f"{label}: missing or reordered global ordinal")
        expected = counters.get(episode, 0)
        if panel.integer(a["attempt_number"], label + ".attempt_number") != expected:
            raise ValueError(f"{label}: missing or reordered per-episode attempt")
        if episode in selected:
            raise ValueError(f"{label}: retry after verified pair is forbidden, irrespective of quality")
        counters[episode] = expected + 1
        plan = panel.digest_field(a["plan_sha256"], label + ".plan_sha256")
        if plans.setdefault(episode, plan) != plan:
            raise ValueError(f"{label}: changed episode plan on retry")
        digest = panel.digest_field(a["evidence_sha256"], label + ".evidence_sha256")

        status = panel.text(a["status"], label + ".status")
        if status not in RETRYABLE | {VERIFIED}:
            raise ValueError(f"{label}: unrecognized final execution status")
        arms = a["arms"]
        if type(arms) is not list or len(arms) > 2 or (status == VERIFIED and len(arms) != 2):
            raise ValueError(f"{label}: invalid arm coverage")
        for j, arm in enumerate(arms):
            prefix = f"{label}.arms[{j}]"
            panel.obj(arm, ARM_FIELDS, prefix)
            if (panel.integer(arm["arm_index"], prefix + ".arm_index"), arm["role"],
                arm["attempt_id"], arm["episode_id"]) != (j, ROLES[j], ident, episode):
                raise ValueError(f"{prefix}: wrong arm order or parent binding")
            panel.digest_field(arm["evidence_sha256"], prefix + ".evidence_sha256")

        entry = {"episode_id": episode, "attempt_id": ident, "ordinal": i,
                 "plan_sha256": plan, "evidence_sha256": digest}
        if status == VERIFIED:
            selected[episode] = entry
        else:
            failures.append(entry | {"status": status})
    return {
        "status": "offline-attempt-ledger-reconciled", "formal_pass": False,
        "manifest_sha256": manifest_pin, "ledger_sha256": ledger_pin,
        "verified_pair_declarations": [selected[e] for e in episode_digests if e in selected],
        "operational_failures": failures,
        "episodes_without_verified_pair": [e for e in episode_digests if e not in selected],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for kind in ("manifest", "ledger"):
        parser.add_argument(f"--{kind}", required=True, type=Path)
        parser.add_argument(f"--{kind}-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        manifest = open_manifest(args.manifest, args.manifest_sha256)
        raw, _ = read_bound(args.ledger, lambda f: f.read(MAX_LEDGER + 1))
        result = reconcile(manifest, args.manifest_sha256, raw, args.ledger_sha256)
        print(json.dumps(result, ensure_ascii=False))
    except (OSError, OverflowError, ValueError, RecursionError) as exc:
        print(f"attempt ledger: {exc}", file=sys.stderr)
        return 2
    return 1 if result["episodes_without_verified_pair"] else 0


if __name__ == "__main__":
    sys.exit(main())
