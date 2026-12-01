"""Validate resident factor arithmetic and one selected projection in the same arm."""
import re

import check_q57_projection as projection

compact = projection.compact
PREFIX = ("HACHI_Q57_RESIDENT_DEVICE pos=57 layer=39 q_head=9 kv_head=1 width=256 "
          "prior=49:57 self=57:58 lease=2 prior_revision=1 writer=retired reader=retired "
          "scope=resident-factor-direct publish_h2d=4264 query_h2d=3072 d2h=2056 ")
PATTERN = re.compile(re.escape(PREFIX) + "cpu_factor_sha256=" + compact.prior.first.IDENTITY
                     + " device_sha256=" + compact.prior.first.IDENTITY
                     + r" device_f64le_hex=([0-9a-f]{4096}) proof_packet_sha256="
                     + compact.prior.first.IDENTITY + r" proof_packet_le_hex=([0-9a-f]{14672})")
ARCHIVED_STOCK = "10b2d860d57bef176ae8b3630feaaebb979f368e71ebc6530c6d93c189cddbcc"
ARCHIVED_PACKET = "362a9189deb20a2510026339287f546393cb9920df210cc289b41f8658f73f50"


def resident(stdout, stderr, model, control_capture):
    result = compact.check_stdout(stdout, stderr, model, control_capture, pattern=PATTERN)
    if result["source_packet_sha256"] != ARCHIVED_PACKET:
        raise ValueError("real resident proof operands differ from qualified archived compact operands")
    del result["configured_h2d"]
    return {**result, "configured_publish_h2d": 4264, "configured_query_h2d": 3072,
            "factor_writer_retired": True, "factor_reader_retired": True}


def check_stdout(stdout, stderr, model, control_capture):
    result = projection.check_stdout(stdout, stderr, model, control_capture, factor_checker=resident)
    if result["projection_stock_sha256"] != ARCHIVED_STOCK:
        raise ValueError("actual full stock projection input differs from qualified archived floor")
    if not result["selected_head_changed_coordinates"]:
        raise ValueError("selected head has no observable change")
    return {**result, "schema": "hachi-q57-resident-selected-projection-v1",
            "stock_floor_matches_archived": True, "operands_match_archived": True}


if __name__ == "__main__":
    raise SystemExit(projection.main(check_stdout))
