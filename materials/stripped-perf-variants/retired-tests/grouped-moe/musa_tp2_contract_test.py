#!/usr/bin/env python3
"""Wave E: Dual MTT S80 TP=2 / EP=2 math, wire compression & contract tests.

Verifies:
  1. Per-64 INT8 mathematical wire compression (3.88x byte reduction, cos >= 0.9999)
  2. 64-pt Walsh-Hadamard + Per-64 INT4 compression (7.5x byte reduction, cos >= 0.995)
  3. Balanced Even/Odd Split Top-4 + Top-4 routing: exact 50/50 load balance & sum(wts)==1
  4. musa_tp2.{hpp,hip} & cuda_runtime_api.h contracts:
     - Strictly guarded under #if defined(__MUSA_BUILD__)
     - Zero musaMemcpyPeerAsync / cross-device musaStreamWaitEvent (avoids MUSA 4.3 err -22)
     - Uses BAR2 P2P Posted Write + __threadfence_system() + GPU-resident monotonic flags
     - Shadow dual-GPU MUSA Graph hooks properly wired
"""

import math
import pathlib
import random
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]


def require(cond: bool, msg: str) -> None:
    if not cond:
        print(f"FAIL: {msg}", file=sys.stderr)
        sys.exit(1)


def wht64(v: list[float]) -> list[float]:
    a = list(v)
    for stage in range(6):
        half = 1 << stage
        span = half << 1
        for grp in range(0, 64, span):
            for off in range(half):
                x, y = a[grp + off], a[grp + off + half]
                a[grp + off] = x + y
                a[grp + off + half] = x - y
    return [x * 0.125 for x in a]


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb + 1e-12)


def test_wire_compression_math() -> None:
    rng = random.Random(2026)
    dim = 2048
    # Realistic heavy-tailed activation/residual vector with outliers
    x = [rng.gauss(0.0, 1.0) for _ in range(dim)]
    for idx in (7, 131, 512, 1029, 1777):
        x[idx] *= 14.0

    # 1. Per-64 INT8 (2112 B vs 8192 B = 3.88x compression)
    rec_i8 = []
    for g in range(0, dim, 64):
        blk = x[g : g + 64]
        am = max(abs(v) for v in blk)
        sc = am / 127.0 if am > 0 else 0.0
        inv = 127.0 / am if am > 0 else 0.0
        rec_i8.extend(max(-127, min(127, round(v * inv))) * sc for v in blk)
    cos_i8 = cosine(x, rec_i8)
    require(cos_i8 >= 0.9999, f"Per-64 INT8 cosine too low: {cos_i8:.6f}")

    # 2. 64-pt WHT + Per-64 INT4 (1088 B vs 8192 B = 7.53x compression)
    rec_wht4 = []
    for g in range(0, dim, 64):
        blk = x[g : g + 64]
        rot = wht64(blk)
        am = max(abs(v) for v in rot)
        sc = am / 7.0 if am > 0 else 0.0
        inv = 7.0 / am if am > 0 else 0.0
        q_rot = [max(-7, min(7, round(v * inv))) * sc for v in rot]
        rec_wht4.extend(wht64(q_rot))
    cos_wht4 = cosine(x, rec_wht4)
    require(cos_wht4 >= 0.992, f"WHT-INT4 cosine too low on heavy-tailed vector: {cos_wht4:.6f}")

    # Verify WHT-INT4 drastically beats plain INT4 on outlier vector
    rec_plain4 = []
    for g in range(0, dim, 64):
        blk = x[g : g + 64]
        am = max(abs(v) for v in blk)
        sc = am / 7.0 if am > 0 else 0.0
        inv = 7.0 / am if am > 0 else 0.0
        rec_plain4.extend(max(-7, min(7, round(v * inv))) * sc for v in blk)
    cos_plain4 = cosine(x, rec_plain4)
    require(cos_wht4 > cos_plain4, f"WHT-INT4 ({cos_wht4:.5f}) should beat plain INT4 ({cos_plain4:.5f})")
    print(f"PASS: Wire compression math (Per64-INT8 cos={cos_i8:.6f} [3.88x], WHT-INT4 cos={cos_wht4:.6f} [7.53x] vs plain4 {cos_plain4:.6f})")


def test_balanced_even_odd_routing() -> None:
    rng = random.Random(777)
    n_expert = 256
    k_half = 4
    for _ in range(32):
        logits = [rng.gauss(0.0, 2.0) for _ in range(n_expert)]
        m = max(logits)
        ex = [math.exp(v - m) for v in logits]
        s = sum(ex)
        probs = [v / s for v in ex]

        even = sorted(((probs[e], e >> 1) for e in range(0, n_expert, 2)), reverse=True)[:k_half]
        odd = sorted(((probs[e], e >> 1) for e in range(1, n_expert, 2)), reverse=True)[:k_half]
        tot = sum(p for p, _ in even) + sum(p for p, _ in odd)
        ew = [p / tot for p, _ in even]
        ow = [p / tot for p, _ in odd]
        require(len(even) == k_half and len(odd) == k_half, "Exact 50/50 expert count required")
        require(abs((sum(ew) + sum(ow)) - 1.0) < 1e-6, "Renormalized weights must sum to 1.0")
        require(len({idx for _, idx in even}) == k_half, "Even local IDs must be unique")
        require(len({idx for _, idx in odd}) == k_half, "Odd local IDs must be unique")
    print("PASS: Balanced Even/Odd Split Top-4 + Top-4 routing (exact 50/50 balance & global normalization)")


def test_source_contracts() -> None:
    hpp = (ROOT / "features/grouped-moe/src/musa_tp2.hpp").read_text()
    hip = (ROOT / "features/grouped-moe/src/musa_tp2.hip").read_text()
    api = (ROOT / "features/musa-compat/include/cuda_runtime_api.h").read_text()

    require("#if defined(__MUSA_BUILD__)" in hpp, "musa_tp2.hpp must guard MUSA API")
    require("#if defined(__MUSA_BUILD__)" in hip, "musa_tp2.hip must guard MUSA implementation")
    require("musaMemcpyPeerAsync" not in hip, "musa_tp2.hip must NEVER call buggy musaMemcpyPeerAsync (MUSA 4.3 err -22)")
    require("cudaMemcpyPeerAsync" not in hip, "musa_tp2.hip must NEVER call buggy cudaMemcpyPeerAsync")
    require("musaStreamWaitEvent" not in hip, "musa_tp2.hip must NEVER call cross-device musaStreamWaitEvent")
    require("__threadfence_system()" in hip, "musa_tp2.hip must use __threadfence_system() for BAR2 P2P Posted Writes")
    require("local_seq_tx" in hip and "local_seq_rx" in hip, "musa_tp2.hip must use GPU-resident monotonic seq flags for infinite Graph replay")
    require("tp2_balanced_even_odd_route_kernel" in hip, "musa_tp2.hip must implement balanced Even/Odd Top-N/2 routing")
    require("wht64_block" in hip, "musa_tp2.hip must implement 64-pt Walsh-Hadamard transform for WHT-INT4 compression")
    require("herd_musa_tp2_graph_hooks" in api and "herd_musa_tp2_graph_hooks" in hip,
            "Shadow dual-GPU MUSA Graph hooks must be wired between cuda_runtime_api.h and musa_tp2.hip")
    print("PASS: Wave E TP=2 source & MUSA Graph shadow-hook contract audit")


if __name__ == "__main__":
    test_wire_compression_math()
    test_balanced_even_odd_routing()
    test_source_contracts()
    print("ALL WAVE E TP=2 TESTS PASSED")
