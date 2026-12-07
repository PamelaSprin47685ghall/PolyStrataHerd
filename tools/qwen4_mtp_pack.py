#!/usr/bin/env python3
"""Pack Qwen4-35B-A3B's native blk.40 MTP block for strata --mtp (q4_lite).

Two lossless-source adapters are supported:

  --source q8        MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf
  --source embedded  UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf

The output is the runtime directory consumed by strata::core::MtpDrafter:
experts.bin/experts.txt in NativeExpertLayout order and dense.bin/dense.txt in
its q8_0/bf16/f32 contract.  Q8_0 inputs stay byte-exact wherever the target is
also Q8_0; Q4_K inputs are dequantized and requantized with ggml reference Q8_0
rounding.  BF16/F32 conversions are explicitly audited in pack_manifest.json.

MtpDrafter binds the trunk model's native head and token embedding.  The four
QSA indexer tensors are deliberately not copied: mtp.cpp's drafter owns a dense
attention K/V cache and has no indexer-state reader.  The standalone file's
token_embd/output are likewise not drafter inputs.  Every omitted tensor is
named in the manifest rather than silently dropped.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import shutil
import sys
import tempfile
from dataclasses import dataclass
from typing import Iterable

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
UPSTREAM_TOOLS = REPO_ROOT / "third_party" / "upstream" / "terminal" / "tools"
if str(UPSTREAM_TOOLS) not in sys.path:
    sys.path.insert(0, str(UPSTREAM_TOOLS))

import gguf_reader as G  # noqa: E402
import qwen4_pack as QP  # noqa: E402

# strata::core::geometries/q4_lite.hpp.  Kept as module constants so the unit
# tests can exercise the complete adapter on a small synthetic geometry while
# the production defaults remain pinned to the real contract.
N = 2048
FF = 512
NE = 256
HC = 4
HC_LR = 256
NH = 16
NKV = 2
HD = 256
N_VOCAB = 248320
ALIGN = 256

EXPERT_NAMES = (
    "blk.40.ffn_gate_exps.weight",
    "blk.40.ffn_up_exps.weight",
    "blk.40.ffn_down_exps.weight",
)
INDEXER_NAMES = (
    "blk.40.indexer.q_proj.weight",
    "blk.40.indexer.k_proj.weight",
    "blk.40.indexer.q_norm.weight",
    "blk.40.indexer.k_norm.weight",
)
STANDALONE_GLOBAL_NAMES = ("token_embd.weight", "output.weight")
MATRIX_TYPES = {"Q8_0", "Q4_K"}
TYPE_IDS = {name: type_id for type_id, name in G.GGML_TYPES.items()}


@dataclass(frozen=True)
class DenseSpec:
    source: str
    target: str
    kind: str
    rows: int
    cols: int
    transform: str = "direct"  # direct | row_split | eh_split


def dense_specs() -> list[DenseSpec]:
    """The exact names/shapes read by mtp.cpp, derived from the geometry."""
    h = HC * N
    specs = [
        DenseSpec("blk.40.attn_q.weight", "self_attn.q_proj.weight", "q8_0", 2 * NH * HD, N),
        DenseSpec("blk.40.attn_k.weight", "self_attn.k_proj.weight", "q8_0", NKV * HD, N),
        DenseSpec("blk.40.attn_v.weight", "self_attn.v_proj.weight", "q8_0", NKV * HD, N),
        DenseSpec("blk.40.attn_output.weight", "self_attn.o_proj.weight", "q8_0", N, NH * HD),
        DenseSpec("blk.40.attn_q_norm.weight", "self_attn.q_norm.weight", "f32", 1, HD),
        DenseSpec("blk.40.attn_k_norm.weight", "self_attn.k_norm.weight", "f32", 1, HD),
        DenseSpec("blk.40.ffn_gate_shexp.weight", "mlp.shared_expert.gate_proj.weight", "q8_0", FF, N),
        DenseSpec("blk.40.ffn_up_shexp.weight", "mlp.shared_expert.up_proj.weight", "q8_0", FF, N),
        DenseSpec("blk.40.ffn_down_shexp.weight", "mlp.shared_expert.down_proj.weight", "q8_0", N, FF),
        DenseSpec("blk.40.ffn_gate_inp.weight", "mlp.gate.weight", "bf16", NE, N),
        DenseSpec("blk.40.ffn_gate_inp_shexp.weight", "mlp.shared_expert_gate.weight", "bf16", 1, N),
        DenseSpec("blk.40.hc_attn_norm.weight", "attn_hyper_connection.hc_norm.weight", "f32", 1, h),
        DenseSpec("blk.40.hc_attn_up.weight", "attn_hyper_connection.input_mix_weight_up.weight", "bf16", h, HC_LR),
        DenseSpec("blk.40.hc_attn_down_inject.weight", "attn_hyper_connection.input_mix_weight_down.weight", "bf16", HC_LR, h, "row_split"),
        DenseSpec("blk.40.hc_attn_down_inject.weight", "attn_hyper_connection.block_inject_weight.weight", "bf16", HC, h, "row_split"),
        DenseSpec("blk.40.hc_ffn_norm.weight", "mlp_hyper_connection.hc_norm.weight", "f32", 1, h),
        DenseSpec("blk.40.hc_ffn_up.weight", "mlp_hyper_connection.input_mix_weight_up.weight", "bf16", h, HC_LR),
        DenseSpec("blk.40.hc_ffn_down_inject.weight", "mlp_hyper_connection.input_mix_weight_down.weight", "bf16", HC_LR, h, "row_split"),
        DenseSpec("blk.40.hc_ffn_down_inject.weight", "mlp_hyper_connection.block_inject_weight.weight", "bf16", HC, h, "row_split"),
        DenseSpec("blk.40.nextn.eh_proj.weight", "fc_embedding.weight", "q8_0", N, N, "eh_split"),
        DenseSpec("blk.40.nextn.eh_proj.weight", "fc_hidden.weight", "q8_0", N, N, "eh_split"),
        # Qwen4 RMSNorm multiplies by w directly.  Unlike Flash-Next's Gemma
        # norm, mtp_rt.py's unconditional +1 must NOT be applied here.
        DenseSpec("blk.40.nextn.enorm.weight", "pre_fc_norm_embedding.weight", "f32", 1, N),
        DenseSpec("blk.40.nextn.hnorm.weight", "pre_fc_norm_hidden.weight", "f32", 1, h),
        DenseSpec("blk.40.nextn.hc_head_norm.weight", "hyper_connection_mixer.hc_norm.weight", "f32", 1, h),
        DenseSpec("blk.40.nextn.hc_head_down.weight", "hyper_connection_mixer.input_mix_weight_down.weight", "bf16", HC_LR, h),
        DenseSpec("blk.40.nextn.hc_head_up.weight", "hyper_connection_mixer.input_mix_weight_up.weight", "bf16", h, HC_LR),
    ]
    return specs


def source_shapes() -> dict[str, tuple[int, ...]]:
    h = HC * N
    shapes = {
        "blk.40.attn_q.weight": (N, 2 * NH * HD),
        "blk.40.attn_k.weight": (N, NKV * HD),
        "blk.40.attn_v.weight": (N, NKV * HD),
        "blk.40.attn_output.weight": (NH * HD, N),
        "blk.40.attn_q_norm.weight": (HD,),
        "blk.40.attn_k_norm.weight": (HD,),
        "blk.40.ffn_gate_shexp.weight": (N, FF),
        "blk.40.ffn_up_shexp.weight": (N, FF),
        "blk.40.ffn_down_shexp.weight": (FF, N),
        "blk.40.ffn_gate_inp.weight": (N, NE),
        "blk.40.ffn_gate_inp_shexp.weight": (N,),
        "blk.40.hc_attn_norm.weight": (h,),
        "blk.40.hc_attn_up.weight": (HC_LR, h),
        "blk.40.hc_attn_down_inject.weight": (h, HC_LR + HC),
        "blk.40.hc_ffn_norm.weight": (h,),
        "blk.40.hc_ffn_up.weight": (HC_LR, h),
        "blk.40.hc_ffn_down_inject.weight": (h, HC_LR + HC),
        "blk.40.nextn.eh_proj.weight": (2 * N, N),
        "blk.40.nextn.enorm.weight": (N,),
        "blk.40.nextn.hnorm.weight": (h,),
        "blk.40.nextn.hc_head_norm.weight": (h,),
        "blk.40.nextn.hc_head_down.weight": (h, HC_LR),
        "blk.40.nextn.hc_head_up.weight": (HC_LR, h),
        "blk.40.ffn_gate_exps.weight": (N, FF, NE),
        "blk.40.ffn_up_exps.weight": (N, FF, NE),
        "blk.40.ffn_down_exps.weight": (FF, N, NE),
        # Parsed and shape-checked even though MtpDrafter does not read them.
        "blk.40.indexer.q_proj.weight": (N, 512),
        "blk.40.indexer.k_proj.weight": (N, 128),
        "blk.40.indexer.q_norm.weight": (128,),
        "blk.40.indexer.k_norm.weight": (128,),
        "token_embd.weight": (N, N_VOCAB),
        "output.weight": (N, N_VOCAB),
    }
    return shapes


def q8_0(values: np.ndarray) -> bytes:
    """ggml quantize_row_q8_0_ref, including its half-away-from-zero rounding."""
    x = np.ascontiguousarray(values, dtype=np.float32).reshape(-1, 32)
    if not np.isfinite(x).all():
        raise ValueError("non-finite input to Q8_0 quantizer")
    amax = np.abs(x).max(axis=1)
    d = amax / np.float32(127.0)
    inv = np.where(d > 0, np.float32(1.0) / np.where(d > 0, d, np.float32(1.0)), np.float32(0.0))
    v = x * inv[:, None]
    q = (np.sign(v) * np.floor(np.abs(v) + np.float32(0.5))).astype(np.int8)
    out = np.empty((x.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.astype("<f2").view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def dequant_q8_0(raw: np.ndarray) -> np.ndarray:
    b = np.ascontiguousarray(raw, dtype=np.uint8).reshape(-1, 34)
    d = b[:, :2].copy().view("<f2").reshape(-1).astype(np.float32)
    q = b[:, 2:].view(np.int8).astype(np.float32)
    return (q * d[:, None]).reshape(-1)


def _finite_values(values: np.ndarray, what: str) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError(f"{what}: non-finite weights")
    return values


def _error_record(source: str, source_type: str, target: str, method: str, ref: np.ndarray, raw: bytes,
                  kind: str, rows: int, cols: int) -> dict:
    if kind == "f32":
        got = np.frombuffer(raw, dtype="<f4").astype(np.float32)
    elif kind == "bf16":
        got = (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
    elif kind == "q8_0":
        got = dequant_q8_0(np.frombuffer(raw, dtype=np.uint8))
    else:
        raise ValueError(f"unknown dense kind {kind}")
    ref = np.asarray(ref, dtype=np.float32).reshape(-1)
    if got.size != ref.size or got.size != rows * cols:
        raise ValueError(f"{target}: converted size {got.size}, expected {rows * cols}")
    diff = got.astype(np.float64) - ref.astype(np.float64)
    max_abs = float(np.max(np.abs(diff))) if diff.size else 0.0
    denom = math.sqrt(float(np.mean(ref.astype(np.float64) ** 2))) if ref.size else 0.0
    rel_rms = math.sqrt(float(np.mean(diff ** 2))) / denom if denom > 0 else (0.0 if max_abs == 0 else math.inf)
    return {
        "source": source,
        "source_type": source_type,
        "target": target,
        "method": method,
        "exact": bool(np.array_equal(got, ref)),
        "max_abs_error": max_abs,
        "relative_rms_error": rel_rms,
        "rows": rows,
        "cols": cols,
        "bytes": len(raw),
    }


def convert_dense(info: G.TensorInfo, raw: np.ndarray, spec: DenseSpec) -> tuple[bytes, dict]:
    """Convert one source tensor (or one slice of it) to a dense.txt entry."""
    if spec.kind not in {"q8_0", "bf16", "f32"}:
        raise ValueError(f"{spec.target}: unsupported kind {spec.kind}")
    if spec.transform == "row_split":
        if raw.size % info.shape[1]:
            raise ValueError(f"{info.name}: truncated row data")
        row_bytes = raw.size // info.shape[1]
        matrix = raw.reshape(info.shape[1], row_bytes)
        start = 0 if spec.target.endswith("input_mix_weight_down.weight") else HC_LR
        selected = matrix[start : start + spec.rows]
        ref = QP.dequantize_f32(selected.reshape(-1), info.type_name).reshape(spec.rows, spec.cols)
        out = QP.f32_to_bf16_rne(ref)
        return out, _error_record(info.name, info.type_name, spec.target, f"{info.type_name}->bf16 rne row slice", ref, out,
                                  "bf16", spec.rows, spec.cols)
    if spec.transform == "eh_split":
        if tuple(info.shape) != (2 * N, N):
            raise ValueError(f"{info.name}: eh_proj shape {info.shape}, expected {(2 * N, N)}")
        hidden = spec.target == "fc_hidden.weight"
        if info.type_name == "Q8_0":
            row_bytes = QP.row_bytes_for(2 * N, "Q8_0")
            half_bytes = QP.row_bytes_for(N, "Q8_0")
            matrix = raw.reshape(N, row_bytes)
            selected = matrix[:, half_bytes:] if hidden else matrix[:, :half_bytes]
            out = np.ascontiguousarray(selected).tobytes()
            ref = dequant_q8_0(np.frombuffer(out, dtype=np.uint8)).reshape(N, N)
            return out, _error_record(info.name, info.type_name, spec.target, "bit-exact Q8_0 column-block slice", ref, out,
                                      "q8_0", N, N)
        ref = QP.dequantize_f32(raw, info.type_name).reshape(N, 2 * N)
        ref = ref[:, N:] if hidden else ref[:, :N]
        out = q8_0(ref)
        return out, _error_record(info.name, info.type_name, spec.target, f"{info.type_name}->q8_0 reference; column split", ref,
                                  out, "q8_0", N, N)

    expected_shape = (spec.cols, spec.rows) if spec.rows > 1 else (spec.cols,)
    if tuple(info.shape) != expected_shape:
        raise ValueError(f"{info.name}: shape {info.shape}, expected {expected_shape} for {spec.target}")
    if spec.kind == "f32":
        if info.type_name != "F32":
            raise ValueError(f"{info.name}: {spec.target} requires F32, got {info.type_name}")
        ref = _finite_values(np.frombuffer(raw, dtype="<f4"), info.name)
        out = raw.tobytes()
        return out, _error_record(info.name, info.type_name, spec.target, "verbatim F32 (Qwen4 RMSNorm: no +1)", ref, out,
                                  "f32", spec.rows, spec.cols)
    ref = _finite_values(QP.dequantize_f32(raw, info.type_name), info.name).reshape(spec.rows, spec.cols)
    if spec.kind == "bf16":
        if info.type_name == "BF16":
            out, method = raw.tobytes(), "verbatim BF16"
        else:
            out, method = QP.f32_to_bf16_rne(ref), f"{info.type_name}->bf16 rne"
    else:
        if info.type_name == "Q8_0":
            out, method = raw.tobytes(), "verbatim Q8_0"
        else:
            out, method = q8_0(ref), f"{info.type_name}->q8_0 reference"
    return out, _error_record(info.name, info.type_name, spec.target, method, ref, out, spec.kind, spec.rows, spec.cols)


def _expected_type(name: str) -> set[str]:
    if name in INDEXER_NAMES:
        return {"F32", "BF16"} if name.endswith("_norm.weight") else {"BF16"}
    if name.endswith(("_norm.weight", "ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight", "nextn.enorm.weight", "nextn.hnorm.weight")):
        return {"F32"}
    return MATRIX_TYPES


def validate_source(reader: G.GGUFFile, source_kind: str, file_size: int | None = None) -> dict[str, G.TensorInfo]:
    if reader.metadata.get("general.architecture") != "qwen4exp":
        raise ValueError(f"unsupported architecture {reader.metadata.get('general.architecture')!r}; expected qwen4exp")
    if file_size is None:
        file_size = reader.path.stat().st_size
    by_name: dict[str, G.TensorInfo] = {}
    ranges: list[tuple[int, int, str]] = []
    for info in reader.tensors:
        if info.name in by_name:
            raise ValueError(f"duplicate tensor {info.name}")
        by_name[info.name] = info
    expected = source_shapes()
    required = set(expected) - set(STANDALONE_GLOBAL_NAMES)
    if source_kind == "q8":
        required.update(STANDALONE_GLOBAL_NAMES)
    missing = sorted(required - set(by_name))
    if missing:
        raise ValueError(f"missing tensor(s): {', '.join(missing)}")
    unexpected = sorted(name for name in by_name if name.startswith("blk.40.") and name not in expected)
    if unexpected:
        raise ValueError(f"unexpected blk.40 tensor(s): {', '.join(unexpected)}")
    for name in sorted(required):
        info = by_name[name]
        if tuple(info.shape) != expected[name]:
            raise ValueError(f"{name}: shape {info.shape}, expected {expected[name]}")
        if info.type_name not in _expected_type(name):
            raise ValueError(f"{name}: type {info.type_name}, expected one of {sorted(_expected_type(name))}")
        size = info.expected_bytes()
        if size is None:
            raise ValueError(f"{name}: no byte geometry for {info.type_name} {info.shape}")
        start = reader.data_start + info.offset
        if start < reader.data_start or start + size > file_size:
            raise ValueError(f"{name}: data range [{start}, {start + size}) exceeds file size {file_size}")
        ranges.append((start, start + size, name))
    ranges.sort()
    for (_, end, left), (start, _, right) in zip(ranges, ranges[1:]):
        if start < end:
            raise ValueError(f"overlapping source tensors: {left} and {right}")
    gate, up, down = (by_name[name] for name in EXPERT_NAMES)
    if gate.type_name != up.type_name:
        raise ValueError(f"expert gate/up types differ: {gate.type_name}/{up.type_name}")
    if gate.type_name not in MATRIX_TYPES or down.type_name not in MATRIX_TYPES:
        raise ValueError("expert types must be Q8_0 or Q4_K")
    return by_name


def write_native_experts(reader: G.GGUFFile, mm: np.memmap, by_name: dict[str, G.TensorInfo], path: pathlib.Path) -> dict:
    infos = [by_name[name] for name in EXPERT_NAMES]
    per_expert = []
    for info in infos:
        size = info.expected_bytes()
        if size is None or size % NE:
            raise ValueError(f"{info.name}: expert byte count is not divisible by {NE}")
        per_expert.append(size // NE)
    blob_bytes = sum(per_expert)
    placements = []
    with path.open("wb") as out:
        for expert in range(NE):
            dst_off = out.tell()
            for info, count in zip(infos, per_expert):
                start = reader.data_start + info.offset + expert * count
                out.write(mm[start : start + count])
            placements.append({"expert": expert, "offset": dst_off, "bytes": blob_bytes})
    if path.stat().st_size != NE * blob_bytes:
        raise ValueError("experts.bin size mismatch after write")
    return {
        "format": "native",
        "gu_type": infos[0].type_id,
        "d_type": infos[2].type_id,
        "gu_type_name": infos[0].type_name,
        "d_type_name": infos[2].type_name,
        "n_expert": NE,
        "n_embd": N,
        "n_ff": FF,
        "blob_bytes": blob_bytes,
        "source_per_expert_bytes": dict(zip(EXPERT_NAMES, per_expert)),
        "first_placements": placements[:2],
        "last_placement": placements[-1],
    }


def _sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pack_qwen4_mtp(source: pathlib.Path | str, out: pathlib.Path | str, source_kind: str, force: bool = False,
                    *, source_sha256: list[str] | None = None) -> dict:
    source, out = pathlib.Path(source), pathlib.Path(out)
    if source_kind not in {"q8", "embedded"}:
        raise ValueError("source_kind must be q8 or embedded")
    if not source.is_file():
        raise ValueError(f"source GGUF not found: {source}")
    if out.exists() and any(out.iterdir()) and not force:
        raise ValueError(f"output directory is not empty (use --force): {out}")
    shards = QP.discover_shards(source) if source_kind == "embedded" else [source]
    signatures = [QP._source_signature(path) for path in shards]
    if source_sha256 is not None:
        if len(source_sha256) != len(shards) or any(len(digest) != 64 or
                any(c not in '0123456789abcdefABCDEF' for c in digest) for digest in source_sha256):
            raise ValueError("provide one SHA-256 digest per source shard, in shard order")
        for path, want in zip(shards, source_sha256):
            got = _sha256(path)
            if got != want.lower():
                raise ValueError(f"{path.name}: SHA-256 mismatch (got {got})")
    files = [G.GGUFFile(path) for path in shards]
    QP.validate_shards(files)
    reader = files[0]
    by_name = validate_source(reader, source_kind)
    mm = np.memmap(source, dtype=np.uint8, mode="r")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = pathlib.Path(tempfile.mkdtemp(prefix=out.name + ".tmp-", dir=out.parent))
    try:
        expert_meta = write_native_experts(reader, mm, by_name, tmp / "experts.bin")
        (tmp / "experts.txt").write_text(
            f"format native\n"
            f"gu_type {expert_meta['gu_type']}\n"
            f"d_type {expert_meta['d_type']}\n"
            f"n_expert {NE}\n"
            f"n_embd {N}\n"
            f"n_ff {FF}\n"
            f"blob_bytes {expert_meta['blob_bytes']}\n",
            encoding="utf-8",
        )
        records = []
        lines = []
        offset = 0
        with (tmp / "dense.bin").open("wb") as dense:
            for spec in dense_specs():
                info = by_name[spec.source]
                size = info.expected_bytes()
                if size is None:
                    raise ValueError(f"{info.name}: unknown byte size")
                start = reader.data_start + info.offset
                raw = mm[start : start + size]
                payload, record = convert_dense(info, raw, spec)
                pad = (-offset) % ALIGN
                if pad:
                    dense.write(b"\0" * pad)
                    offset += pad
                dense.write(payload)
                lines.append(f"{spec.target} {spec.kind} {spec.rows} {spec.cols} {offset} {len(payload)}")
                offset += len(payload)
                records.append(record)
        (tmp / "dense.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        ignored = [
            {"name": name, "reason": "MtpDrafter uses dense attention K/V and never reads QSA indexer state (mtp.cpp:511)."}
            for name in INDEXER_NAMES
        ]
        if source_kind == "q8":
            ignored.extend(
                {"name": name, "reason": "MtpDrafter binds the trunk native head/token embedding; standalone globals are not copied."}
                for name in STANDALONE_GLOBAL_NAMES
            )
        manifest = {
            "schema": 1,
            "tool": "tools/qwen4_mtp_pack.py",
            "geometry": "q4_lite",
            "source_kind": source_kind,
            "source": str(source.resolve()),
            "source_bytes": source.stat().st_size,
            "source_shards": signatures,
            "source_sha256": [digest.lower() for digest in source_sha256] if source_sha256 is not None else None,
            "source_tensor_count": len(reader.tensors),
            "source_blk40_tensor_count": sum(info.name.startswith("blk.40.") for info in reader.tensors),
            "n_trunk_layers": 40,
            "mtp_layer": 40,
            "n_expert": NE,
            "dense_tensor_count": len(records),
            "dense_bin_bytes": offset,
            "experts_bin_bytes": (tmp / "experts.bin").stat().st_size,
            "experts": expert_meta,
            "required_mtp_hnorm": "stream",
            "rms_norm_semantics": "Qwen4 direct weight multiply; no Flash-Next Gemma +1",
            "ignored_tensors": ignored,
            "conversions": records,
            "sha256": {name: _sha256(tmp / name) for name in ("dense.bin", "dense.txt", "experts.bin", "experts.txt")},
        }
        if signatures != [QP._source_signature(path) for path in shards]:
            raise ValueError("source shards changed during MTP pack")
        (tmp / "pack_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        if out.exists():
            backup = out.parent / (out.name + ".old-" + str(os.getpid()))
            out.rename(backup)
            try:
                tmp.rename(out)
            except Exception:
                backup.rename(out)
                raise
            shutil.rmtree(backup)
        else:
            tmp.rename(out)
        return manifest
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)
        del mm


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True, help="standalone MTP GGUF or main shard containing blk.40")
    ap.add_argument("--source", choices=("q8", "embedded"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--source-sha256", action="append", metavar="HEX",
                    help="Verify trusted SHA-256; repeat once per source shard, in shard order")
    args = ap.parse_args()
    manifest = pack_qwen4_mtp(args.gguf, args.out, args.source, args.force, source_sha256=args.source_sha256)
    print(
        f"qwen4_mtp_pack: {manifest['source_kind']} -> {args.out}\n"
        f"  dense: {manifest['dense_tensor_count']} tensors, {manifest['dense_bin_bytes']} B\n"
        f"  experts: {manifest['n_expert']} x {manifest['experts']['blob_bytes']} B "
        f"({manifest['experts']['gu_type_name']}/{manifest['experts']['d_type_name']})\n"
        f"  ignored: {len(manifest['ignored_tensors'])} tensors (listed in pack_manifest.json)\n"
        f"  use: strata --mtp {args.out} --spec 4 --mtp-hnorm stream --expert-profile runtime/qwen4-35b-a3b/pack-q4lite/profile.bin"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
