#!/usr/bin/env python3
"""Validate a private Hachi V2 full-head receipt without launching a model."""
import argparse
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
import struct

import check_first_lease as v1
import check_replay as replay

PREFIX = (v1.PREFIX.replace("DIAG_V1", "DIAG_V2").replace(" coordinate=255", ""))
ORDER = tuple((rank, arm) for rank in (1, 8) for arm in ("joined", "k", "v"))
NUMBER = v1.NUMBER
CHANNEL = r"(none|0|[1-9][0-9]{0,2})"
PATTERN = re.compile(re.escape(PREFIX) + "model_sha256_external=" + v1.IDENTITY
                     + " rotary_policy_sha256=" + v1.IDENTITY
                     + "".join(f" rank{r}_{arm}_tv={NUMBER} rank{r}_{arm}_max={NUMBER}"
                               f" rank{r}_{arm}_l2={NUMBER} rank{r}_{arm}_channel={CHANNEL}"
                               for r, arm in ORDER))


def check_stdout(stdout, stderr, experts, exit_code, verified_model):
    if not re.fullmatch(v1.IDENTITY, verified_model) or verified_model == "0"*64:
        raise ValueError("expected independent nonzero model SHA-256")
    out = stdout.splitlines()
    markers = [i for i, line in enumerate(out) if line.startswith("HACHI_")]
    if len(markers) != 3:
        raise ValueError("expected exactly input, V2 and completion records")
    match = PATTERN.fullmatch(out.pop(markers[1]))
    if not match:
        raise ValueError("wrong V2 scope, ticket, support, or fixed rank/arm set")
    seen_model, policy, *numbers = match.groups()
    if seen_model != verified_model:
        raise ValueError("externally qualified model identity mismatch")
    fnv = replay.records("\n".join(out), stderr, experts, exit_code)
    capture = next(m for line in stderr.splitlines() if (m := replay.CAPTURE.fullmatch(line)))
    _, _, rot, theta, _, _ = capture.groups()
    theta_bits = int.from_bytes(struct.pack(">f", float(theta)), "big")
    if int(rot)<2 or hashlib.sha256(f"{v1.NATIVE}{int(rot)}/theta-f32-bits/{theta_bits}".encode()).hexdigest()!=policy:
        raise ValueError("rotary policy disagrees with first accepted event")
    metrics = {}
    for index, (rank, arm) in enumerate(ORDER):
        tv_text, max_text, l2_text, channel = numbers[4*index:4*index+4]
        tv, maximum, l2 = map(Decimal, (tv_text, max_text, l2_text))
        channel = None if channel=="none" else int(channel)
        # Allow only tiny rounding slack for the recomposed norm, never a
        # model quality gate. With D256: L_inf <= L2 <= 16*L_inf.
        factor = Decimal("1.00000000000001")
        if (not 0 <= tv <= factor or maximum > l2*factor or l2 > 16*maximum*factor
            or (channel is None)!=(maximum==0) or (channel is not None and channel>=256)
            or (arm=="v" and tv!=0)):
            raise ValueError("inconsistent V2 full-head arithmetic")
        metrics.setdefault(str(rank), {})[arm] = {
            "observed_weight_tv": tv_text, "max_abs": max_text, "l2": l2_text,
            "first_max_channel": channel}
    for row in metrics.values():
        if Decimal(row["joined"]["observed_weight_tv"]) != Decimal(row["k"]["observed_weight_tv"]):
            raise ValueError("joint and K-only share the exact same score arrays")
    return {"schema":"hachi-first-lease-diagnostic-v2", "expert_fnv64":fnv,
            "model_sha256_external":seen_model, "rotary_policy_sha256":policy,
            "query_position":7, "support":list(range(8)), "accepted":[0,57],
            "query_head":9, "kv_head":1, "width":256, "layer":39,
            "native_route":"ordinary-causal", "rank_metrics":metrics,
            "packed_native_parity":None, "native_output_match":None, "active_bank":False,
            "compression_quality":"not-assessed", "formal_pass":False}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("stdout","stderr","logits","prompt","forced","exit-file"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--expected-experts", type=int, required=True)
    p.add_argument("--independently-verified-model-sha256", required=True)
    a = p.parse_args()
    try:
        if a.exit_file.read_text() != "0\n":
            raise ValueError("expected actual successful exit receipt")
        for path, expected, limit in ((a.prompt,replay.PROMPT,406),(a.forced,replay.FORCED,224)):
            with path.open("rb") as f:
                data=f.read(limit+1)
            if len(data)>limit or hashlib.sha256(data).hexdigest()!=expected:
                raise ValueError("candidate fixture SHA-256 mismatch")
        result=check_stdout(a.stdout.read_text(),a.stderr.read_text(),a.expected_experts,0,
                            a.independently_verified_model_sha256)
        result["logits_sha256"]=replay.raw_rows(a.logits)
        print(json.dumps(result,sort_keys=True,allow_nan=False))
        return 0
    except (OSError, ValueError, ArithmeticError, struct.error) as exc:
        p.exit(2,f"Hachi first lease V2 receipt: {exc}\n")


if __name__=="__main__":
    raise SystemExit(main())
