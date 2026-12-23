#!/usr/bin/env python3
"""Reproduce the frozen TP3 working model, not an empirical hardware limit.

Optionally compare the model with the 20c0acdd receipt's measure/joint directory.
The original inputs are independent of any measured engine latency.
--bus accepts raw rocm_tp3_bus_calibration.hip output. Its useful-byte
sensitivities are independent alternatives, not additive latency contributions.
"""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import rocm_tp3_workload as workload
from rocm_tp3_audit import PROMPT, require

E, H, RANKS = workload.E, workload.H, workload.RANKS
LAYERS, TOP, EXPERTS, FF = 40, 8, 256, 512
AR = 2 * LAYERS
SLOT_OPS = 2 * 3 * E * FF
CHUNK = 1024
BODY = PROMPT - 1
R4_TX = AR * 4 * E * 2
BUS_PATHS = {
    # Bytes per rank for the whole interval (read, write, calls).
    "vram_read": (512 << 20, 0, 1),
    "vram_read_write": (512 << 20, 512 << 20, 1),
    "coherent_D2H": (0, 16 << 20, 1),
    "coherent_H2D": (32 << 20, 0, 1),
    "coherent_duplex": (32 << 20, 16 << 20, 1),
    "exchange_64B": (128 * AR, 64 * AR, AR),
    "exchange_R4": (2 * R4_TX, R4_TX, AR),
}


def _bus_interval(line, prefix, rd, wr, calls=None):
    """All rounded fields must admit one common unrounded time in microseconds."""
    wall = calls is not None
    time = "wall_us" if wall else "event_us"
    fields = [time]
    if wall:
        fields.extend(("wall_us_per_call", "aggregate_read_GBs", "aggregate_write_GBs"))
    else:
        fields.extend(("read_GBs", "write_GBs", "total_GBs"))
    values = {}
    require(line.startswith(prefix + " "), f"unexpected bus record: {line}")
    for key, token in zip(fields, line[len(prefix) + 1:].split(), strict=True):
        digits = 3 if key == time else 5 if key.endswith("GBs") else 4
        match = re.fullmatch(rf"{key}=([0-9]+\.[0-9]{{{digits}}})", token)
        require(match, f"bad {key}: {line}")
        values[key] = float(match[1])
    us = values[time]
    require(0 < us < 1e6, f"invalid bus interval: {line}")
    lo, hi = us - 0.0005, us + 0.0005
    if wall:
        avg = values["wall_us_per_call"]
        lo = max(lo, calls * (avg - 0.00005))
        hi = min(hi, calls * (avg + 0.00005))
    counts = (rd, wr) if wall else (rd, wr, rd + wr)
    for key, size in zip(fields[-len(counts):], counts, strict=True):
        rate = values[key]
        if not size:
            require(rate == 0, f"nonzero {key} with empty payload")
        else:
            # Decimal GB/s = B / (1000 * us). Rates have five decimal places.
            lo = max(lo, size / (1000 * (rate + 0.000005)))
            if rate:
                hi = min(hi, size / (1000 * (rate - 0.000005)))
    require(lo <= hi + 1e-9, f"inconsistent bus rates or call count: {line}")
    return values


def parse_bus(text):
    lines = text.splitlines()
    cards = len(RANKS)
    require(len(lines) == cards + len(BUS_PATHS) * (cards + 1) + 1
            and text.endswith("\nPASS\n"), "not a complete bus calibration")
    for rank in range(cards):
        m = re.fullmatch(rf"rank={rank} name=AMD Radeon RX 6800 clock_khz=([0-9]+)", lines[rank])
        require(m and 0 < int(m[1]) < 500000, f"wrong rank or clock: {lines[rank]}")
    records = iter(lines[cards:-1])
    paths = {}
    for name, (rd, wr, calls) in BUS_PATHS.items():
        prefix = (f"path={name} per_rank_read_B={rd} per_rank_write_B={wr} "
                  f"calls={calls} samples=7")
        wall = _bus_interval(next(records), prefix, cards * rd, cards * wr, calls)
        ranks = [_bus_interval(next(records), f"path={name} rank={r}", rd, wr)
                 for r in range(cards)]
        paths[name] = dict(per_rank_read_B=rd, per_rank_write_B=wr, calls=calls,
                           samples=7, **wall, ranks=ranks)
    return paths


def bus_sensitivity(path, body, timed):
    raw = path.read_bytes()
    paths = parse_bus(raw.decode("ascii"))

    def coherent(tx):
        # One wall interval already includes all three concurrent ranks.
        # Duplex uses independent buffers; it does not wait for AR peers.
        factor = tx / paths["coherent_duplex"]["per_rank_write_B"] / 1000
        return dict(
            rank_tx_B=tx, rank_rx_B=2 * tx,
            tx_only_wall_ms=paths["coherent_D2H"]["wall_us"] * factor,
            rx_only_wall_ms=paths["coherent_H2D"]["wall_us"] * factor,
            duplex_wall_ms=paths["coherent_duplex"]["wall_us"] * factor,
            duplex_event_ms=[r["event_us"] * factor for r in paths["coherent_duplex"]["ranks"]],
        )

    pp = coherent(sum(body["rank_AR_tx_B_by_chunk"]))
    r4 = coherent(R4_TX)
    # Same 80 calls and FP16 volume as R4. Not the production fused chain.
    r4["exchange_wall_ms"] = paths["exchange_R4"]["wall_us"] / 1000
    r4["small_control_wall_ms"] = paths["exchange_64B"]["wall_us"] / 1000
    if timed:
        # Use the verified 334-position window, not a guessed context length.
        sizes = [r["logical_uniform_B"] for r in timed["ranks"]]
        vram = dict(logical_B=sizes, beats=timed["beats"])
        for name in ("vram_read", "vram_read_write"):
            probe = paths[name]
            sweep = probe["per_rank_read_B"] + probe["per_rank_write_B"]
            ms = [size * r["event_us"] / (1000 * sweep)
                  for size, r in zip(sizes, probe["ranks"], strict=True)]
            vram[name] = dict(event_ms=ms, slowest_ms=max(ms))
        r4["uniform_vram"] = vram
    return dict(sha256=hashlib.sha256(raw).hexdigest(), paths=paths, pp2015=pp, r4=r4)


def frozen(raw):
    groups = raw["group_summary_bytes"]
    dense = sum(groups["blk.0-39:" + k] for k in ("GDN", "QSA", "Shared_MoE")) / 3
    replicated = groups["blk.0-39:GR_hc"] + groups["blk.0-39:Router"]
    routed = groups["blk.0-39:Routed_MoE"] / 3
    bandwidth = round(mean(raw["triad_GBs"]), 2)
    gemm = round(mean(raw["gemm_fp16_512x2048x2048_TFs"]), 2)
    work = {
        "experts": SLOT_OPS * TOP * CHUNK * LAYERS / 3,
        "dense_proxy": 2 * CHUNK * dense / raw["assumed_dense_bytes_per_parameter"],
        "replicated_proxy": 2 * CHUNK * replicated,
    }
    compute = sum(work.values()) / (gemm * 1e9)
    communication = AR * (
        raw["host_write_4MiB_grid120_ms"] + raw["host_read_8MiB_grid15_ms"]
    )
    pp1024 = round(compute + communication, 3)
    scaled = pp1024 * PROMPT / CHUNK
    unique = EXPERTS * (1 - (1 - TOP / EXPERTS) ** 4)
    weights = {
        "experts": routed * unique / EXPERTS,
        "dense": dense,
        "replicated": replicated,
        "head": groups["global:output.weight"] / 3,
    }
    vram = sum(weights.values()) / (bandwidth * 1e6)
    one, two = (round(mean(raw[f"ar{i}_fp16_us"]), 2) for i in (1, 2))
    communication_us = {
        "optimistic": one + 3 * raw["assumed_extra_row_us"],
        "linear": one + 3 * (two - one),
        "two_pairs": 2 * two,
    }
    estimates = {
        k: round(vram + AR * us / 1000, 3) for k, us in communication_us.items()
    }
    require(
        pp1024 == 322.855
        and estimates == {"optimistic": 7.488, "linear": 10.348, "two_pairs": 10.551},
        "historical results not reproduced",
    )
    return {
        "triad_GBs": bandwidth,
        "gemm_TFs": gemm,
        "pp1024_ops": work,
        "pp1024_compute_ms": compute,
        "pp1024_communication_ms": communication,
        "pp1024_vram_ms_not_added": (routed + dense + replicated) / (bandwidth * 1e6),
        "pp1024_ms": pp1024,
        "pp2016_ms": scaled,
        "pp2015_sensitivity_ms": pp1024 * BODY / CHUNK,
        "pp_limit_ms": round(scaled / 0.8, 2),
        "r4_global_unique_per_layer": unique,
        "r4_rank_weight_B": weights,
        "r4_rank_total_B": sum(weights.values()),
        "r4_vram_ms": vram,
        "r4_communication_us_per_AR": communication_us,
        "r4_verify_ms": estimates,
        "r4_limit_ms": round(estimates["optimistic"] / 0.8, 3),
    }


def body_work(raw):
    # The 20c0acdd R8 projection loops load one expert's codes per group of
    # up to 8 routes. GU skips unused rows; DOWN executes a padded group.
    chunks = [CHUNK, BODY - CHUNK]
    slots = LAYERS * TOP * BODY
    low = slots // 8
    high = low + len(chunks) * LAYERS * (7 * EXPERTS // 8)
    ranks = []
    gemm = round(mean(raw["gemm_fp16_512x2048x2048_TFs"]), 2)
    for i, ((v, h, k, b, _, _), dot) in enumerate(
        zip(RANKS, raw["later_u8_dot4_TOPs"], strict=True)
    ):
        c, q = 128 * v, 256 * h
        # §5.56: no shared half or gate on rank 2 during prefill.
        main = (
            30 * E * (4 * c + 2 * v)
            + 10 * E * (3 * q + 512 * k + 640)
            + AR * H * (260 + 256)
            + LAYERS * E * EXPERTS
            + E * (H + E)
        )
        if i != 2:
            main += LAYERS * E * (1 + 3 * 256)
        store = 4 * 4096 * E + H * (260 + 256) + E * (128 + 512 * k)
        nonrouted = 2 * BODY * (main + store)
        uniform = nonrouted + slots * SLOT_OPS * b / EXPERTS
        ranks.append(
            dict(
                rank=i,
                nonrouted_ops=nonrouted,
                uniform_projection_ops=uniform,
                gemm_proxy_ms=uniform / (gemm * 1e9),
                dot4_proxy_ms=uniform / (dot * 1e9),
            )
        )
    return {
        "chunks": chunks,
        "rank_AR_tx_B_by_chunk": [AR * n * E * 2 for n in chunks],
        "rank_AR_rx_B_by_chunk": [AR * n * E * 4 for n in chunks],
        "valid_slots": slots,
        "R8_groups_range": [low, high],
        "R8_weight_code_requests_B_range": [n * 3 * E * FF // 2 for n in (low, high)],
        "R8_expert_ops_range": [slots * SLOT_OPS, (2 * slots + 8 * high) * 2 * E * FF],
        "ranks": ranks,
    }


def prefill_trace(path):
    # Grid Y covers owned experts, not the number of nonempty buckets.
    expected = Counter()
    for rank, (_, _, _, b, _, _) in enumerate(RANKS, 1):
        for name, x, y, wg, calls in (
            (
                "imma_u4_moe_prefill_gu_dp4a_r8_kernel<true, false, true, true>",
                2048,
                b,
                128,
                160,
            ),
            ("imma_u4_moe_prefill_local_quant_512_kernel<false>", 1024, b, 128, 160),
            (
                "imma_u4_moe_prefill_down_dp4a_r8_kernel<true, true, false, false>",
                8192,
                b,
                128,
                160,
            ),
            ("sym_tp3_allreduce_bulk_fp16_gr_norm_kernel", 4096, 1, 256, 160),
            ("sym_tp3_moe_sum_allreduce_bulk_fp16_gr_norm_kernel", 4096, 1, 256, 152),
            ("sym_tp3_allreduce_bulk_fp16_kernel", 4096, 1, 256, 8),
        ):
            expected[f"Agent {rank}", name, x, y, wg] = calls
    observed = Counter()
    with path.open(newline="") as fp:
        for row in csv.DictReader(fp):
            name = (
                row["Kernel_Name"]
                .replace("(anonymous namespace)::", "")
                .split("(")[0]
                .split("::")[-1]
            )
            if "bulk_fp16" in name:
                name = name.split("<")[0]
            elif "moe_prefill_" not in name:
                continue
            observed[
                row["Agent_Id"],
                name,
                int(row["Grid_Size_X"]),
                int(row["Grid_Size_Y"]),
                int(row["Workgroup_Size_X"]),
            ] += 1
    require(observed == expected, "not the calibrated prefill kernels or geometry")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("joint", type=Path, nargs="?")
    parser.add_argument("--bus", type=Path, help="raw three-rank calibration log")
    args = parser.parse_args()
    try:
        raw = json.loads(Path(__file__).with_suffix(".json").read_text())
        result = dict(frozen=frozen(raw), body=body_work(raw))
        timed = None
        if args.joint:
            path = args.joint / "trace_11/replay_kernel_trace.csv"
            trace = path if path.exists() else None
            measured = workload.estimate(
                SimpleNamespace(joint=args.joint, dumps=None, trace=trace)
            )
            timed = measured["windows"]["timed"]
            if trace:
                prefill_trace(trace)
            result["trace96_checked"] = bool(trace)
            for key, limit in [("pp", "pp_limit_ms"), ("decode", "r4_limit_ms")]:
                values = measured[key]
                require(
                    values["limit_ms"] == result["frozen"][limit],
                    "inconsistent threshold",
                )
                result[key] = {
                    k: values[k]
                    for k in ("mean_ms", "work_model_fraction", "within_limit")
                }
            result["pp_hot_pairs_ms"] = [
                sum(run["hot_ms"][i : i + 2])
                for run in measured["pp"]["runs"]
                for i in (0, 2)
            ]
        if args.bus:
            result["bus"] = bus_sensitivity(args.bus, result["body"], timed)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        OSError,
        ZeroDivisionError,
    ) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
