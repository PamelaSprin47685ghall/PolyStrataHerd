#!/usr/bin/env python3
"""Adversarial TDD RED contract test for Sage/Qwen35 CUDA Hachi/VMM cold-plane reclaim."""

from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
import resource
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cuda_model_paths import write_model


kTwoMiB = 2 * 1024 * 1024
kMaxLogitDelta = 4e-4
kVocab = 8
kAttnLayers = frozenset({0, 2})
kGdnLayers = frozenset({1})

SEAL_RE = re.compile(
    r"\[herd-hachi\] CUDA Qwen35 seal layer=(\d+) prefix=(\d+) sink=(\d+) "
    r"middle=(\d+) recent=(\d+) scb_head=(-?\d+) ranks=(\d+)/(\d+) "
    r"eb_head=(-?\d+) kept=(\d+)"
)
RELEASE_RE = re.compile(
    r"\[herd\] Qwen35 VMM cold KV released (\d+) bytes \(layer (\d+), bank (\d+) bytes\)"
)


def qwen35_vmm_fixture(path: Path, n_kv: int) -> None:
    """Build a deterministic qwen35moe GGUF: 2 full-attn layers + 1 interior GDN layer.

    Geometry: dim=256, n_head=4, n_kv in {1, 2}, head_dim=256, n_rot=64.
    Distinct layer/head projections ensure non-degenerate, position-sensitive logits so
    unmapped cold-page reads, skipped layers, or wrong RoPE/archive handling fail loudly.
    """
    dim, head, n_head, n_rot = 256, 256, 4, 64
    s_dim, k_heads, v_heads = 128, 1, 2
    d_inner = v_heads * s_dim
    conv_dim = 2 * k_heads * s_dim + d_inner
    weights = []

    def floats(name: str, shape: tuple[int, ...], values) -> None:
        count = math.prod(shape)
        if isinstance(values, (int, float)):
            payload = struct.pack("<f", float(values)) * count
        else:
            payload = struct.pack(f"<{count}f", *values)
        weights.append((name, shape, 0, payload))

    def map_rows(name: str, cols: int, rows: int, shift: int, scale: float) -> None:
        floats(
            name,
            (cols, rows),
            (
                scale
                * (
                    1.0
                    if c == (r + shift) % cols
                    else -0.37
                    if c == (3 * r + 5 + shift) % cols
                    else 0.006 * (((r * 7 + c * 3 + shift) % 11) - 5)
                )
                for r in range(rows)
                for c in range(cols)
            ),
        )

    map_rows("token_embd.weight", dim, kVocab, 0, 1.0)
    floats("output_norm.weight", (dim,), 1.0)

    # Layer 0: full attention, Layer 1: GDN, Layer 2: full attention.
    for layer, is_gdn in enumerate((False, True, False)):
        p = f"blk.{layer}."
        floats(p + "attn_norm.weight", (dim,), 1.0)
        floats(p + "post_attention_norm.weight", (dim,), 1.0)
        if is_gdn:
            map_rows(p + "attn_qkv.weight", dim, conv_dim, 7 * layer + 1, 0.75)
            map_rows(p + "attn_gate.weight", dim, d_inner, 3 * layer + 2, 0.55)
            floats(p + "ssm_conv1d.weight", (4, conv_dim), (0.06, -0.1, 0.2, 0.8) * conv_dim)
            floats(p + "ssm_dt.bias", (v_heads,), -0.2)
            floats(p + "ssm_a", (v_heads,), -0.9)
            map_rows(p + "ssm_alpha.weight", dim, v_heads, 0, 0.04)
            map_rows(p + "ssm_beta.weight", dim, v_heads, 2, 0.16)
            floats(p + "ssm_norm.weight", (s_dim,), 1.0)
            map_rows(p + "ssm_out.weight", d_inner, dim, 2 * layer + 1, 0.42)
        else:
            # Qwen35 interleaves each query head with its output gate (2 * n_head * head).
            map_rows(p + "attn_q.weight", dim, 2 * n_head * head, 5 * layer + 3, 0.45)
            map_rows(p + "attn_k.weight", dim, n_kv * head, 11 * layer + 7, 0.40)
            map_rows(p + "attn_v.weight", dim, n_kv * head, 13 * layer + 9, 0.40)
            map_rows(p + "attn_output.weight", n_head * head, dim, 17 * layer + 5, 0.28)
            floats(p + "attn_q_norm.weight", (head,), 1.0)
            floats(p + "attn_k_norm.weight", (head,), 1.0)
        floats(p + "ffn_gate_inp.weight", (dim, 1), 0.0)
        floats(p + "ffn_gate_inp_shexp.weight", (dim,), 0.0)
        for name, cols, rows in (("gate", dim, 32), ("up", dim, 32), ("down", 32, dim)):
            weights.append((p + f"ffn_{name}_exps.weight", (cols, rows, 1), 8, bytes(cols * rows // 32 * 34)))
            floats(p + f"ffn_{name}_shexp.weight", (cols, rows), 0.0)

    geometry = {
        "attention.head_count": n_head,
        "attention.head_count_kv": n_kv,
        "attention.key_length": head,
        "attention.value_length": head,
        "context_length": 16384,
        "rope.dimension_count": n_rot,
        "rope.dimension_sections": [11, 11, 10],
        "ssm.state_size": s_dim,
        "ssm.group_count": k_heads,
        "ssm.time_step_rank": v_heads,
        "ssm.inner_size": d_inner,
        "ssm.conv_kernel": 4,
    }
    write_model(path, "qwen35moe", dim, 3, geometry, weights)


def clean_env(**overrides: str | None) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HERD_", "STRATA_"))}
    for k, v in overrides.items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = v
    return env


@dataclass(frozen=True)
class RefusalCase:
    name: str
    binary: str  # "product" or "diagnostic"
    model: str   # "2kv" or "1kv"
    env: dict[str, str | None]
    expect_stderr: str


# Constrained combinatorial table of fail-closed rejection subsets (R1-R5 + multi-fault interactions).
REFUSAL_CASES: tuple[RefusalCase, ...] = (
    RefusalCase(
        name="R1_product_service_blocks_sage_hachi_vmm",
        binary="product",
        model="2kv",
        env={
            "HERD_MODULES": "turboquant-kv",
            "HERD_TQ_KV": "saw4k4v",
            "HERD_HACHI": "1",
            "HERD_SAGE_HACHI_VMM": "1",
            "HERD_SEAM_TRACE": "1",
        },
        expect_stderr="HERD_SAGE_HACHI_VMM=1 requires a diagnostic executable",
    ),
    RefusalCase(
        name="R2_diagnostic_invalid_value_2",
        binary="diagnostic",
        model="2kv",
        env={
            "HERD_MODULES": "turboquant-kv",
            "HERD_TQ_KV": "saw4k4v",
            "HERD_HACHI": "1",
            "HERD_SAGE_HACHI_VMM": "2",
        },
        expect_stderr="HERD_SAGE_HACHI_VMM=1 requires a diagnostic executable",
    ),
    RefusalCase(
        name="R2b_diagnostic_invalid_string_yes",
        binary="diagnostic",
        model="2kv",
        env={
            "HERD_MODULES": "turboquant-kv",
            "HERD_TQ_KV": "saw4k4v",
            "HERD_HACHI": "1",
            "HERD_SAGE_HACHI_VMM": "yes",
        },
        expect_stderr="HERD_SAGE_HACHI_VMM=1 requires a diagnostic executable",
    ),
    RefusalCase(
        name="R3_diagnostic_native_kv_none_refused",
        binary="diagnostic",
        model="2kv",
        env={
            "HERD_MODULES": "turboquant-kv",
            "HERD_TQ_KV": "none",
            "HERD_SAGE_HACHI_VMM": "1",
        },
        expect_stderr="HERD_SAGE_HACHI_VMM=1 requires a diagnostic executable and compressed HERD_TQ_KV",
    ),
    RefusalCase(
        name="R3b_diagnostic_unset_tq_kv_refused",
        binary="diagnostic",
        model="2kv",
        env={
            "HERD_MODULES": "turboquant-kv",
            "HERD_TQ_KV": None,
            "HERD_SAGE_HACHI_VMM": "1",
        },
        expect_stderr="HERD_SAGE_HACHI_VMM=1 requires a diagnostic executable and compressed HERD_TQ_KV",
    ),
    RefusalCase(
        name="R4_diagnostic_missing_hachi_unset",
        binary="diagnostic",
        model="2kv",
        env={
            "HERD_MODULES": "turboquant-kv",
            "HERD_TQ_KV": "saw4k4v",
            "HERD_HACHI": None,
            "HERD_SAGE_HACHI_VMM": "1",
        },
        expect_stderr="Qwen35 Hachi VMM requires HERD_HACHI=1",
    ),
    RefusalCase(
        name="R4b_diagnostic_hachi_explicit_zero",
        binary="diagnostic",
        model="2kv",
        env={
            "HERD_MODULES": "turboquant-kv",
            "HERD_TQ_KV": "saw4k4v",
            "HERD_HACHI": "0",
            "HERD_SAGE_HACHI_VMM": "1",
        },
        expect_stderr="Qwen35 Hachi VMM requires HERD_HACHI=1",
    ),
    RefusalCase(
        name="R5_diagnostic_single_kv_head_refused",
        binary="diagnostic",
        model="1kv",
        env={
            "HERD_MODULES": "turboquant-kv",
            "HERD_TQ_KV": "saw4k4v",
            "HERD_HACHI": "1",
            "HERD_SAGE_HACHI_VMM": "1",
        },
        expect_stderr="Qwen35 Hachi VMM requires two KV heads",
    ),
    RefusalCase(
        name="R2_R3_combined_preflight_precedence",
        binary="diagnostic",
        model="1kv",
        env={
            "HERD_MODULES": "turboquant-kv",
            "HERD_TQ_KV": "none",
            "HERD_SAGE_HACHI_VMM": "2",
        },
        expect_stderr="HERD_SAGE_HACHI_VMM=1 requires a diagnostic executable",
    ),
    RefusalCase(
        name="R4_R5_combined_missing_hachi_and_1kv_fails_closed",
        binary="diagnostic",
        model="1kv",
        env={
            "HERD_MODULES": "turboquant-kv",
            "HERD_TQ_KV": "saw4k4v",
            "HERD_HACHI": None,
            "HERD_SAGE_HACHI_VMM": "1",
        },
        expect_stderr="Qwen35 Hachi VMM requires HERD_HACHI=1",
    ),
)


def run_refusal_table(product_exe: str, state_exe: str, models: dict[str, Path]) -> None:
    for case in REFUSAL_CASES:
        model = models[case.model]
        if case.binary == "product":
            cmd = [
                product_exe,
                "--model", str(model),
                "--tokens", "0,1,2",
                "--max-new", "1",
                "--kv", "q8_0",
                "--max-context", "64",
                "--prompt-batch", "32",
                "--no-graphs",
                "--no-draft",
                "--lookup", "0",
                "--threads", "2",
            ]
        else:
            cmd = [state_exe, str(model), "cold-vmm", "native", "eager"]
        result = subprocess.run(
            cmd,
            env=clean_env(**case.env),
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert result.returncode != 0, (case.name, "expected non-zero exit", result)
        assert not result.stdout, (case.name, "refusal must emit empty stdout", result)
        assert case.expect_stderr in result.stderr, (
            case.name,
            f"missing expected refusal {case.expect_stderr!r}",
            result.stderr,
        )
        assert "Qwen35 VMM cold KV released" not in result.stderr, (
            case.name,
            "refused run must never release pages",
            result.stderr,
        )


def parse_logits(stdout: str, label: str) -> list[list[float]]:
    rows = []
    for line in stdout.splitlines():
        if line.startswith("logits "):
            values = [float(x) for x in line.split()[1:]]
            assert len(values) == kVocab, (label, "wrong vocab width", len(values))
            assert all(math.isfinite(v) for v in values), (label, "non-finite logit", values)
            rows.append(values)
    assert len(rows) >= 8, (label, "expected >= 8 logit checkpoints across cold-vmm lifecycle", len(rows))
    return rows


def parse_seals(stderr: str) -> dict[int, tuple[int, int, int]]:
    seals: dict[int, tuple[int, int, int]] = {}
    for match in SEAL_RE.finditer(stderr):
        layer = int(match.group(1))
        prefix = int(match.group(2))
        scb_head = int(match.group(6))
        eb_head = int(match.group(9))
        seals[layer] = (prefix, scb_head, eb_head)
    return seals


def parse_releases(stderr: str) -> dict[int, list[tuple[int, int]]]:
    releases: dict[int, list[tuple[int, int]]] = {}
    for match in RELEASE_RE.finditer(stderr):
        freed = int(match.group(1))
        layer = int(match.group(2))
        bank = int(match.group(3))
        releases.setdefault(layer, []).append((freed, bank))
    return releases


def run_vmm_lifecycle(state_exe: str, model_2kv: Path) -> None:
    base_env = {
        "HERD_MODULES": "turboquant-kv",
        "HERD_TQ_KV": "saw4k4v",
        "HERD_HACHI": "1",
        "HERD_SEAM_TRACE": "1",
        "HERD_HACHI_MIN_KEYS": "512",
        "HERD_HACHI_SINK": "16",
        "HERD_HACHI_RECENT": "32",
        "HERD_HACHI_RANK": "8",
        "HERD_HACHI_EB_KEEP": "0.125",
        "HERD_HACHI_AUTO_ROUTE": "0",
    }

    arms: dict[str, list[list[float]]] = {}
    for label, vmm_setting in (("unset", None), ("off", "0"), ("on", "1")):
        result = subprocess.run(
            [state_exe, str(model_2kv), "cold-vmm", "native", "eager"],
            env=clean_env(**base_env, HERD_SAGE_HACHI_VMM=vmm_setting),
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == 0, (label, result)
        assert "state ownership PASS" in result.stdout, (label, result.stdout, result.stderr)

        seals = parse_seals(result.stderr)
        assert set(seals.keys()) == kAttnLayers, (
            label,
            "expected seals on exact full-attention layers {0, 2} (never GDN layer 1)",
            seals,
            result.stderr,
        )
        assert not (set(seals.keys()) & kGdnLayers), (label, "GDN layer must not seal", seals)
        for layer, (prefix, scb_head, eb_head) in seals.items():
            assert prefix >= 8192, (label, layer, "expected >= 8192 sealed prefix", prefix)
            assert scb_head >= 0 and eb_head >= 0, (label, layer, "both SCB and EB heads must seal", scb_head, eb_head)

        releases = parse_releases(result.stderr)
        if vmm_setting == "1":
            assert set(releases.keys()) == kAttnLayers, (
                label,
                "every full-attention layer must reclaim cold KV pages",
                releases,
                result.stderr,
            )
            for layer, events in releases.items():
                assert events, (label, layer, "empty release events")
                assert any(freed >= kTwoMiB and freed > bank > 0 for freed, bank in events), (
                    label,
                    layer,
                    "expected >= 2 MiB net physical reclaim exceeding bank bytes",
                    events,
                )
        else:
            assert not releases, (label, "VMM-off control must not release cold KV pages", releases)

        arms[label] = parse_logits(result.stdout, label)

    # Anti-degeneracy check: distinct lifecycle checkpoints must not collapse to identical logits.
    on_rows = arms["on"]
    spread = max(
        abs(a - b)
        for i, row_a in enumerate(on_rows)
        for row_b in on_rows[i + 1 :]
        for a, b in zip(row_a, row_b)
    )
    assert spread > 1e-4, ("degenerate constant logits across cold-vmm lifecycle", on_rows)

    # Unset and explicit "0" must agree tightly.
    assert len(arms["unset"]) == len(arms["off"]) == len(on_rows), {k: len(v) for k, v in arms.items()}
    off_drift = max(abs(x - y) for a, b in zip(arms["unset"], arms["off"]) for x, y in zip(a, b))
    assert off_drift <= 1e-6, ("unset vs HERD_SAGE_HACHI_VMM=0 drifted", off_drift)

    # VMM=1 must match VMM=0 across seal, window+keep rollback, partial restore, reset, and rerun.
    max_delta = max(abs(x - y) for a, b in zip(arms["off"], on_rows) for x, y in zip(a, b))
    assert max_delta <= kMaxLogitDelta, (
        f"cold-vmm logits diverged from VMM=0 control: max_delta={max_delta:.6g} > {kMaxLogitDelta}",
        arms["off"],
        on_rows,
    )
    print(
        f"Qwen35 cold-vmm PASS: {len(REFUSAL_CASES)} refusal cases, "
        f"{len(on_rows)} logit checkpoints, max_delta={max_delta:.6g}"
    )


def main(argv: list[str]) -> None:
    if hasattr(resource, "RLIMIT_CORE"):
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if len(argv) != 3:
        raise SystemExit(f"usage: {argv[0]} <strata-poly-exe> <herd-cuda-qwen35-state-test-exe>")
    product_exe, state_exe = argv[1], argv[2]
    with tempfile.TemporaryDirectory(dir=".") as work:
        root = Path(work)
        models = {
            "2kv": root / "qwen35-2kv-cold-vmm.gguf",
            "1kv": root / "qwen35-1kv-cold-vmm.gguf",
        }
        qwen35_vmm_fixture(models["2kv"], n_kv=2)
        qwen35_vmm_fixture(models["1kv"], n_kv=1)
        run_refusal_table(product_exe, state_exe, models)
        run_vmm_lifecycle(state_exe, models["2kv"])


if __name__ == "__main__":
    main(sys.argv)
