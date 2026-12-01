#!/usr/bin/env python3
"""Offline structural and numeric reconciliation of *declared* P1 pair receipts.

This does not launch the model, prove where scores came from, check raw
logits/expert placement, admit native repeats, or authorize a quality pass.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys

import p1_panel_manifest as panel
from p1_frozen_pair import open_manifest

SCHEMA = "herd-p1-declared-panel-receipts-v1"
RECEIPT_LIMIT = 2 * 1024 * 1024
RECEIPT_FIELDS = {
    "episode_id", "episode_sha256", "selected_rows", "logits_sha256",
    "row_kl", "row_top1_match",
}


def decode_receipts(raw):
    def unique(pairs):
        result = {}
        for k, v in pairs:
            if k in result:
                raise ValueError(f"duplicate receipt JSON field: {k}")
            result[k] = v
        return result

    def reject_constant(name):
        raise ValueError(f"nonfinite receipt JSON number: {name}")

    return json.loads(raw.decode("utf-8"), object_pairs_hook=unique,
                      parse_constant=reject_constant)


def metrics(rows):
    count = len(rows)
    if not count:
        raise ValueError("empty score group")
    scores, matches = zip(*rows)
    maximum = max(scores)
    try:
        average = math.fsum(scores) / count
    except OverflowError:
        average = (math.fsum(x / maximum for x in scores) / count) * maximum
    matched = sum(matches)
    failed = []
    if average > 0.01:
        failed.append("mean_kl")
    if maximum > 0.1:
        failed.append("max_kl")
    if 20 * matched < 19 * count:
        failed.append("top1")
    return {"count": count, "mean_kl": average, "max_kl": maximum,
            "top1_matches": matched, "top1_fraction": matched / count,
            "failed_limits": failed}


def reconcile(manifest, expected_sha256, bundle):
    """Require a complete manifest and 200 ordered, uniquely identified declarations."""
    pinned = panel.digest_field(expected_sha256, "expected manifest SHA-256")
    checked = panel.validate_manifest(manifest)
    if checked["manifest_sha256"] != pinned:
        raise ValueError("manifest does not match separately frozen SHA-256")
    panel.obj(bundle, {"schema", "manifest_sha256", "identities", "episodes"}, "receipt bundle")
    if bundle["schema"] != SCHEMA or bundle["manifest_sha256"] != pinned:
        raise ValueError("receipt bundle schema or frozen manifest identity mismatch")
    if bundle["identities"] != manifest["identities"]:
        raise ValueError("declared execution identities disagree with manifest")
    episodes = bundle["episodes"]
    if type(episodes) is not list or len(episodes) != panel.COUNTS["episodes"]:
        raise ValueError("receipt bundle must contain exactly 200 episode records")

    seen = set()
    selected, by_band, by_domain, by_cell = [], defaultdict(list), defaultdict(list), defaultdict(list)
    episode_results = {}
    for index, (ep, receipt) in enumerate(zip(manifest["episodes"], episodes)):
        field = f"receipts.episodes[{index}]"
        panel.obj(receipt, RECEIPT_FIELDS, field)
        case = panel.ident(receipt["episode_id"], field + ".episode_id")
        if case in seen:
            raise ValueError(f"{field}: duplicate episode ID {case}")
        seen.add(case)
        if case != ep["id"]:
            raise ValueError(f"{field}: episode order/identity mismatch")
        if receipt["episode_sha256"] != panel.digest(ep):
            raise ValueError(f"{field}: frozen episode digest mismatch")
        rows = receipt["selected_rows"]
        if type(rows) is not list or any(type(i) is not int for i in rows) or rows != ep["selected_rows"]:
            raise ValueError(f"{field}: frozen selected row indices mismatch")
        role_digests = panel.obj(receipt["logits_sha256"], {"control", "candidate"}, field + ".logits_sha256")
        for role, digest in role_digests.items():
            panel.digest_field(digest, field + ".logits_sha256." + role)
        values = receipt["row_kl"]
        match = receipt["row_top1_match"]
        if (type(values) is not list or len(values) != panel.FORCED + 1 or
                any(type(v) not in (int, float) or v < 0 for v in values)):
            raise ValueError(f"{field}: require 33 finite nonnegative row KL values")
        try:
            values = [float(v) for v in values]
        except OverflowError as exc:
            raise ValueError(f"{field}: row KL overflows binary64") from exc
        if not all(map(math.isfinite, values)):
            raise ValueError(f"{field}: require finite row KL values")
        if (type(match) is not list or len(match) != panel.FORCED + 1 or
                any(type(v) is not bool for v in match)):
            raise ValueError(f"{field}: require 33 boolean row top-1 outcomes")
        full_rows = list(zip(values, match))
        episode_results[case] = metrics(full_rows)
        chosen = [full_rows[i] for i in ep["selected_rows"]]
        selected.extend(chosen)
        by_band[ep["band"]].extend(chosen)
        by_domain[ep["domain"]].extend(chosen)
        by_cell[(ep["band"], ep["domain"])].extend(chosen)

    if (len(selected) != 2200 or any(len(rows) != 550 for rows in by_band.values()) or
            any(len(rows) != 440 for rows in by_domain.values()) or
            any(len(rows) != 110 for rows in by_cell.values())):
        raise ValueError("reconciled panel row quotas disagree with frozen design")
    pooled = metrics(selected)
    bands = {b: metrics(by_band[b]) for b in panel.BANDS}
    domains = {d: metrics(by_domain[d]) for d in panel.DOMAINS}
    cells = {b: {d: metrics(by_cell[b, d]) for d in panel.DOMAINS} for b in panel.BANDS}
    all_groups = [pooled, *bands.values(), *domains.values(), *episode_results.values(),
                  *(record for group in cells.values() for record in group.values())]
    return {
        "status": "offline-reconciled",
        "formal_pass": False,
        "declared_numeric_limits_met": not any(x["failed_limits"] for x in all_groups),
        "manifest_sha256": pinned,
        "unverified": [
            "runtime identity, effective configuration, expert placement and owner coverage",
            "raw logits, their digests, and row metric derivation",
            "native-repeat evidence, independent content freeze and auxiliary statistics",
        ],
        "overall": pooled, "by_band": bands, "by_domain": domains, "by_cell": cells,
        "by_episode": episode_results,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--receipts", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        m = open_manifest(args.manifest, args.expected_sha256)
        with args.receipts.open("rb") as f:
            raw = f.read(RECEIPT_LIMIT + 1)
        if len(raw) > RECEIPT_LIMIT:
            raise ValueError("receipt bundle exceeds 2 MiB")
        report = reconcile(m, args.expected_sha256, decode_receipts(raw))
        report["receipt_bundle_sha256"] = hashlib.sha256(raw).hexdigest()
        print(json.dumps(report, ensure_ascii=False, allow_nan=False))
    except (OSError, ValueError, OverflowError, RecursionError) as exc:
        print(f"panel reconcile: {exc}", file=sys.stderr)
        return 2
    return 0 if report["declared_numeric_limits_met"] else 1


if __name__ == "__main__":
    sys.exit(main())
