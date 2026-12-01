"""Strict post-load receipt check, not an execution or quality attestation."""
import re

import p1_logits_witness as witness

MARKER = "P1_EFFECTIVE "
CACHE = re.compile(r"strata-poly: cache set ([1-9][0-9]*) experts fnv ([0-9a-f]{16})")
COMMON = {
    "schema": "herd-p1-effective-v1", "backend": "hip", "pos": 0,
    "max_context": 128, "max_rows": 128, "prompt_batch": 128, "batch": 0,
    "sequences": 1, "graphs": False, "draft": False, "draft_active": False,
    "window": 1, "kv_format": "q8_0", "kv_grow": True, "kv_resident": 0,
    "kv_ring": 0, "vocab": 248320, "total_experts": 10240,
    "experts_frozen": True, "expert_swaps": 0,
}
ARMS = {"control": ("native-q8", "none"), "candidate": ("saw", "g64-native-reader")}


def verify_arm(stderr, role, experts):
    if role not in ARMS or type(experts) is not int or not 1 <= experts <= 10240:
        raise ValueError("invalid role or expected expert count")
    lines = stderr.splitlines()
    records = [line for line in lines if line.startswith("P1_EFFECTIVE")]
    if len(records) != 1 or not records[0].startswith(MARKER):
        raise ValueError(f"{role}: expected one effective profile marker")
    actual = witness.decode_json(records[0][len(MARKER):])
    owner, profile = ARMS[role]
    expected = COMMON | {"gpu_experts": experts, "owner": owner, "owner_profile": profile}
    if type(actual) is not dict or actual.keys() != expected.keys() | {"device"}:
        raise ValueError(f"{role}: unexpected effective profile fields")
    for key, value in expected.items():
        if type(actual[key]) is not type(value) or actual[key] != value:
            raise ValueError(f"{role}: effective {key} does not match")
    if type(actual["device"]) is not int or actual["device"] < 0:
        raise ValueError(f"{role}: invalid effective device")
    counts = [line for line in lines if line.startswith("strata-poly: cache set")]
    placement = CACHE.fullmatch(counts[0]) if len(counts) == 1 else None
    if not placement or int(placement[1]) != actual["gpu_experts"]:
        raise ValueError(f"{role}: missing or mismatched observed expert fingerprint")
    return {"effective": actual, "expert_set_fnv64": placement[2]}


def verify_pair(control_stderr, candidate_stderr, *, experts, expert_profile_sha256=None):
    """Validate effective options and FNV agreement, never equate FNV with SHA."""
    if expert_profile_sha256 is not None:
        raise ValueError("expert profile SHA-256 requires a verified full expert inventory")
    control = verify_arm(control_stderr, "control", experts)
    candidate = verify_arm(candidate_stderr, "candidate", experts)
    if control["effective"]["device"] != candidate["effective"]["device"]:
        raise ValueError("paired effective devices differ")
    if control["expert_set_fnv64"] != candidate["expert_set_fnv64"]:
        raise ValueError("paired observed expert placement fingerprints differ")
    return {"control": control, "candidate": candidate}
