#!/usr/bin/env python3
"""Offline lossless pack adapter: Qwen4-35B-A3B (Unsloth fused GGUF) -> strata (q4_lite).

Produces an out-of-repo pack directory (default: runtime/qwen4-35b-a3b/pack-q4lite/)
without modifying either the original GGUF shards or third_party/upstream:

  - trunk-native.gguf     Standalone 40-layer trunk GGUF for `--native`:
                            * normalized qwen4exp metadata (block_count=40, no split.*,
                              no nextn_predict_layers, 40-entry recurrent_layers &
                              compress_ratios, preserved PLE hash constants & RoPE keys)
                            * bit-exact row-sliced blk.N.attn_qkv.weight [2048,8192] and
                              blk.N.attn_gate.weight [2048,4096] from attn_qkv_gate (Q4_K)
                            * bit-exact copies of token_embd, output, ssm_out, attn_{q,k,v,output},
                              ffn_{gate,up,down}_shexp for blk.0..39 (blk.40 MTP excluded)
  - dense.bin + index.txt Engine-form dense weights (blk.0..39 + global output_hc_*):
                            * row-sliced ssm_beta/ssm_alpha from ssm_beta_alpha (Q8_0 -> BF16)
                            * row-sliced hc_{attn,ffn}_{down,inject} from hc_*_down_inject (Q8_0 -> BF16)
                            * BF16 blk.1.ple_key/ple_value, F16 blk.1.ple_conv1d, F32 norms
                            * native placeholder rows for tensors served from trunk-native.gguf
  - native_experts.txt    40-layer (blk.0..39) v3 expert offset table referencing
                          source-shardN.gguf (absolute tensor offsets; no weight copy)
  - source-shardN.gguf   Symlinks to the original source shards
  - source-shard2-ple.gguf Symlink to the shard containing the PLE table
  - conversions.json      Audit trail of all split / converted tensors and max abs error
  - pack_manifest.json    Reproducibility manifest (source files, sizes, trunk/MTP split)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import struct
import sys
from typing import Any

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
UPSTREAM_TOOLS = REPO_ROOT / "third_party" / "upstream" / "terminal" / "tools"
if str(UPSTREAM_TOOLS) not in sys.path:
    sys.path.insert(0, str(UPSTREAM_TOOLS))

import gguf_reader as G  # noqa: E402
from _paths import gguf_lib  # noqa: E402

ALIGN = 64
GGUF_ALIGN = 32
FLOAT_TYPES = {"BF16", "F32", "F16"}
NOT_IN_PACK = {"per_layer_token_embd.weight"}
ROLES = ("gate", "up", "down")

# Engine form table matching upstream tools/iq_pack.py FORM
FORM: dict[str, str] = {
    "ffn_gate_inp.weight": "BF16",
    "ffn_gate_inp_shexp.weight": "BF16",
    "hc_attn_down.weight": "BF16",
    "hc_attn_up.weight": "BF16",
    "hc_attn_inject.weight": "BF16",
    "hc_ffn_down.weight": "BF16",
    "hc_ffn_up.weight": "BF16",
    "hc_ffn_inject.weight": "BF16",
    "output_hc_down.weight": "BF16",
    "output_hc_up.weight": "BF16",
    "indexer.k_proj.weight": "BF16",
    "indexer.q_proj.weight": "BF16",
    "ssm_alpha.weight": "BF16",
    "ssm_beta.weight": "BF16",
    "ple_key.weight": "BF16",
    "ple_value.weight": "BF16",
    "ple_conv1d.weight": "F16",
    "attn_q_norm.weight": "F32",
    "attn_k_norm.weight": "F32",
    "hc_attn_norm.weight": "F32",
    "hc_ffn_norm.weight": "F32",
    "output_hc_norm.weight": "F32",
    "indexer.q_norm.weight": "F32",
    "indexer.k_norm.weight": "F32",
    "ple_norm_conv.weight": "F32",
    "ple_norm_key.weight": "F32",
    "ple_norm_query.weight": "F32",
    "ssm_a": "F32",
    "ssm_conv1d.weight": "F32",
    "ssm_dt.bias": "F32",
    "ssm_norm.weight": "F32",
}
KIND = {"BF16": "4", "F16": "5", "F32": "2"}
NATIVE_PLE_KEY = {"Q2_0", "Q8_0", "IQ3_XXS", "IQ4_XS"}

BLK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")

# Fused tensor split definitions: suffix -> ((first_suffix, first_rows), (second_suffix, second_rows))
# All splits are along dim-1 (row axis, non-contiguous), so each split is a bit-exact byte slice.
FUSED_SPLITS: dict[str, tuple[tuple[str, int], tuple[str, int]]] = {
    "attn_qkv_gate.weight": (("attn_qkv.weight", 8192), ("attn_gate.weight", 4096)),
    "ssm_beta_alpha.weight": (("ssm_beta.weight", 32), ("ssm_alpha.weight", 32)),
    "hc_attn_down_inject.weight": (("hc_attn_down.weight", 256), ("hc_attn_inject.weight", 4)),
    "hc_ffn_down_inject.weight": (("hc_ffn_down.weight", 256), ("hc_ffn_inject.weight", 4)),
}


def row_bytes_for(ne0: int, type_name: str) -> int:
    geom = G.BLOCK_GEOMETRY.get(type_name)
    if geom is None:
        raise ValueError(f"unsupported ggml type {type_name}")
    block_elems, block_bytes = geom
    if ne0 % block_elems != 0:
        raise ValueError(f"ne0={ne0} is not a multiple of block_elems={block_elems} for {type_name}")
    return (ne0 // block_elems) * block_bytes


def split_quant_rows(
    raw: np.ndarray,
    shape: list[int],
    type_name: str,
    rows_a: int,
    rows_b: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Bit-exact split of a 2D GGUF tensor [ne0, ne1] along dim-1 into [ne0, rows_a] and [ne0, rows_b]."""
    if len(shape) != 2:
        raise ValueError(f"expected 2D tensor for row split, got shape={shape}")
    ne0, ne1 = int(shape[0]), int(shape[1])
    if rows_a <= 0 or rows_b <= 0 or rows_a + rows_b != ne1:
        raise ValueError(f"row split ({rows_a}, {rows_b}) does not sum to ne1={ne1}")
    rb = row_bytes_for(ne0, type_name)
    total = ne1 * rb
    if raw.nbytes != total:
        raise ValueError(f"byte size mismatch: got {raw.nbytes}, expected {total} ({ne1} rows x {rb} B)")
    cut = rows_a * rb
    return raw[:cut], raw[cut:]


def dequantize_f32(raw: np.ndarray, type_name: str) -> np.ndarray:
    if type_name == "F32":
        return np.frombuffer(raw, dtype="<f4").copy()
    if type_name == "F16":
        return np.frombuffer(raw, dtype="<f2").astype(np.float32)
    if type_name == "BF16":
        return (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
    gguf = gguf_lib()
    return gguf.quants.dequantize(np.ascontiguousarray(raw), gguf.GGMLQuantizationType[type_name]).astype(
        np.float32
    ).reshape(-1)


def f32_to_bf16_rne(values: np.ndarray) -> bytes:
    """IEEE-754 round-to-nearest-even float32 -> bfloat16."""
    v = np.ascontiguousarray(values, dtype=np.float32).reshape(-1)
    if not np.isfinite(v).all():
        raise ValueError("cannot convert non-finite weights to BF16")
    u = v.view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    bf16 = ((u + rounding_bias) >> np.uint32(16)).astype("<u2")
    return bf16.tobytes()


def form_of(name: str) -> str | None:
    return FORM.get(re.sub(r"^blk\.\d+\.", "", name))


def convert_to_engine_form(
    name: str, type_name: str, raw: np.ndarray
) -> tuple[str, bytes, int, dict[str, Any] | None]:
    """Convert raw tensor bytes to the form expected in dense.bin (matching upstream iq_pack.py)."""
    form = form_of(name)
    if form is None or form == type_name:
        data = bytes(raw)
        return KIND[type_name], data, len(data), None

    values = dequantize_f32(raw, type_name)
    rec: dict[str, Any] = {"src_type": type_name, "dst_type": form}
    if form == "BF16":
        if type_name == "F32":
            u = values.view(np.uint32)
            if not np.count_nonzero(u & 0xFFFF):
                if not np.isfinite(values).all():
                    raise ValueError(f"{name}: non-finite F32 values")
                data = (u >> 16).astype("<u2").tobytes()
                rec.update(method="f32->bf16 exact", exact=True, max_abs_err=0.0)
                return "4", data, len(data), rec
        data = f32_to_bf16_rne(values)
        got = (np.frombuffer(data, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
        err = float(np.max(np.abs(got.astype(np.float64) - values))) if values.size else 0.0
        rec.update(
            method=f"{type_name.lower()}->bf16 rne",
            exact=bool(np.array_equal(got, values)),
            max_abs_err=err,
        )
        return "4", data, len(data), rec
    if form == "F16":
        if not np.isfinite(values).all():
            raise ValueError(f"{name}: non-finite values for F16")
        h = values.astype("<f2")
        if not np.isfinite(h).all():
            raise ValueError(f"{name}: F16 overflow")
        data = h.tobytes()
        err = float(np.max(np.abs(h.astype(np.float64) - values))) if values.size else 0.0
        rec.update(
            method=f"{type_name.lower()}->f16 rne",
            exact=bool(np.array_equal(h.astype(np.float32), values)),
            max_abs_err=err,
        )
        return "5", data, len(data), rec
    # F32
    data = values.astype("<f4").tobytes()
    rec.update(method=f"{type_name.lower()}->f32 widening", exact=True, max_abs_err=0.0)
    return "2", data, len(data), rec


# ---------------------------------------------------------------------------
# Minimal raw-preserving GGUF v3 KV reader + writer
# ---------------------------------------------------------------------------

def _read_gguf_str(fh) -> bytes:
    (n,) = struct.unpack("<Q", fh.read(8))
    return fh.read(n)


def _read_gguf_val_raw(fh, vtype: int) -> bytes:
    info = G.GGUF_META.get(vtype)
    if info is None:
        raise ValueError(f"unknown GGUF metadata type {vtype}")
    name, size = info
    if size is not None:
        return fh.read(size)
    if name == "string":
        raw_s = _read_gguf_str(fh)
        return struct.pack("<Q", len(raw_s)) + raw_s
    # array
    hdr = fh.read(12)
    elem_type, count = struct.unpack("<IQ", hdr)
    ename, esize = G.GGUF_META[elem_type]
    if esize is not None:
        return hdr + fh.read(count * esize)
    parts = [hdr]
    for _ in range(count):
        parts.append(_read_gguf_val_raw(fh, elem_type))
    return b"".join(parts)


def read_raw_gguf_kv(path: pathlib.Path) -> list[tuple[str, int, bytes]]:
    """Read every KV entry from a GGUF v3 header as (key, value_type, raw_value_bytes)."""
    out: list[tuple[str, int, bytes]] = []
    with path.open("rb") as fh:
        magic, version, _n_tensors, n_kv = struct.unpack("<IIQQ", fh.read(24))
        if magic != G.GGUF_MAGIC or version != 3:
            raise ValueError(f"{path}: expected GGUF v3")
        for _ in range(n_kv):
            key = _read_gguf_str(fh).decode("utf-8")
            (vtype,) = struct.unpack("<I", fh.read(4))
            raw = _read_gguf_val_raw(fh, vtype)
            out.append((key, vtype, raw))
    return out


def _truncate_gguf_array_raw(raw: bytes, n: int) -> bytes:
    elem_type, count = struct.unpack("<IQ", raw[:12])
    if count < n:
        raise ValueError(f"cannot truncate array of length {count} to {n}")
    ename, esize = G.GGUF_META[elem_type]
    if esize is None:
        raise ValueError(f"unsupported variable-size array truncation for type {ename}")
    return struct.pack("<IQ", elem_type, n) + raw[12 : 12 + n * esize]


def normalize_trunk_kv(
    raw_kv: list[tuple[str, int, bytes]], n_trunk: int
) -> list[tuple[str, int, bytes]]:
    """Produce 40-layer standalone trunk metadata: drop split.* & nextn_predict_layers, truncate arrays."""
    out: list[tuple[str, int, bytes]] = []
    for key, vtype, raw in raw_kv:
        if key.startswith("split."):
            continue
        if key == "qwen4exp.nextn_predict_layers":
            continue
        if key == "qwen4exp.block_count":
            if vtype == 4:  # u32
                raw = struct.pack("<I", n_trunk)
            elif vtype == 5:  # i32
                raw = struct.pack("<i", n_trunk)
            elif vtype == 10:  # u64
                raw = struct.pack("<Q", n_trunk)
            else:
                vtype, raw = 4, struct.pack("<I", n_trunk)
        elif key in ("qwen4exp.attention.recurrent_layers", "qwen4exp.attention.compress_ratios"):
            raw = _truncate_gguf_array_raw(raw, n_trunk)
        out.append((key, vtype, raw))
    return out


def write_gguf_v3(
    out_path: pathlib.Path,
    kv_entries: list[tuple[str, int, bytes]],
    tensors: list[tuple[str, list[int], int, np.ndarray]],
    alignment: int = GGUF_ALIGN,
) -> None:
    """Write a GGUF v3 file with exact raw tensor payloads (zero re-quantization)."""
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    # Compute tensor offsets relative to data_start
    offsets: list[int] = []
    cur = 0
    for _name, _shape, _tid, payload in tensors:
        offsets.append(cur)
        nbytes = int(payload.nbytes)
        cur += (nbytes + alignment - 1) // alignment * alignment

    with tmp.open("wb") as fh:
        fh.write(struct.pack("<IIQQ", G.GGUF_MAGIC, 3, len(tensors), len(kv_entries)))
        for key, vtype, raw in kv_entries:
            kb = key.encode("utf-8")
            fh.write(struct.pack("<Q", len(kb)))
            fh.write(kb)
            fh.write(struct.pack("<I", vtype))
            fh.write(raw)
        for (name, shape, tid, _payload), off in zip(tensors, offsets):
            nb = name.encode("utf-8")
            fh.write(struct.pack("<Q", len(nb)))
            fh.write(nb)
            fh.write(struct.pack("<I", len(shape)))
            for d in shape:
                fh.write(struct.pack("<Q", int(d)))
            fh.write(struct.pack("<IQ", int(tid), int(off)))
        pos = fh.tell()
        pad = (-pos) % alignment
        if pad:
            fh.write(b"\0" * pad)
        for _name, _shape, _tid, payload in tensors:
            mv = memoryview(payload).cast("B")
            fh.write(mv)
            tpad = (-len(mv)) % alignment
            if tpad:
                fh.write(b"\0" * tpad)
    tmp.replace(out_path)


# ---------------------------------------------------------------------------
# Shard discovery & main pack logic
# ---------------------------------------------------------------------------

def resolve_shard1(path: pathlib.Path) -> pathlib.Path:
    if path.is_dir():
        cands = sorted(path.glob("*-00001-of-*.gguf"))
        if len(cands) == 1:
            return cands[0].absolute()
        if not cands:
            raise FileNotFoundError(f"no *-00001-of-*.gguf found in {path}")
        raise ValueError(f"multiple shard-1 GGUF files in {path}: {[c.name for c in cands]}")
    if not path.is_file():
        raise FileNotFoundError(f"GGUF file not found: {path}")
    return path.absolute()


def discover_shards(shard1: pathlib.Path) -> list[pathlib.Path]:
    m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", shard1.name)
    if not m:
        return [shard1]
    total = int(m.group(2))
    if int(m.group(1)) != 1 or total < 1:
        raise ValueError(f"{shard1.name}: expected the first shard of a nonempty GGUF set")
    paths = [
        shard1.with_name(shard1.name[: m.start()] + f"-{i:05d}-of-{total:05d}.gguf")
        for i in range(1, total + 1)
    ]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError("missing model shards: " + ", ".join(missing))
    return paths


def validate_shards(files: list[G.GGUFFile]) -> None:
    """Check split identity and tensor layouts without scanning the weight payloads."""
    count = len(files)
    total = sum(len(g.tensors) for g in files)
    names = set()
    for i, g in enumerate(files):
        path = g.path
        meta = g.metadata
        split = (meta.get("split.no"), meta.get("split.count"), meta.get("split.tensors.count"))
        if count > 1 or split != (None, None, None):
            if split[:2] != (i, count) or (split[2] != total and (count > 1 or split[2] is not None)):
                raise ValueError(f"{path.name}: inconsistent GGUF split metadata {split}; expected {(i, count, total)}")
        for key in ("general.architecture", "general.name"):
            if key in meta and meta[key] != files[0].metadata.get(key):
                raise ValueError(f"{path.name}: mismatched shard {key}")
        limit = path.stat().st_size - g.data_start
        end = 0
        for t in sorted(g.tensors, key=lambda t: t.offset):
            if t.name in names:
                raise ValueError(f"{path.name}: duplicate tensor {t.name}")
            names.add(t.name)
            if not t.shape or 0 in t.shape:
                raise ValueError(f"{path.name}: invalid shape for {t.name}: {t.shape}")
            size = row_bytes_for(t.shape[0], t.type_name) * (t.elements // t.shape[0])
            if t.offset < end or t.offset % g.alignment or t.offset + size > limit:
                raise ValueError(f"{path.name}: overlapping, misaligned or truncated tensor {t.name}")
            end = t.offset + size


def _source_signature(path: pathlib.Path) -> dict[str, Any]:
    st = path.stat()
    return {"path": str(path), "name": path.name, "size": st.st_size, "device": st.st_dev,
            "inode": st.st_ino, "modified_ns": st.st_mtime_ns, "changed_ns": st.st_ctime_ns}


def write_uniform_profile(out_path: pathlib.Path, n_layers: int, n_expert: int) -> None:
    """Write a strata STRP v1 profile ranking all (layer, expert) pairs in round-robin layer order."""
    total = n_layers * n_expert
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    pairs = np.empty((total, 2), dtype="<u2")
    idx = 0
    for e in range(n_expert):
        for l in range(n_layers):
            pairs[idx, 0] = l
            pairs[idx, 1] = e
            idx += 1
    with tmp.open("wb") as fh:
        fh.write(b"STRP")
        fh.write(struct.pack("<5I", 1, n_layers, n_expert, total, total))
        fh.write(pairs.tobytes())
    tmp.replace(out_path)


def infer_trunk_layers(meta: dict[str, Any]) -> tuple[int, int]:
    arch = meta.get("general.architecture")
    if arch != "qwen4exp":
        raise ValueError(f"expected general.architecture=qwen4exp, got {arch!r}")
    block_count = int(meta["qwen4exp.block_count"])
    n_mtp = int(meta.get("qwen4exp.nextn_predict_layers", 0))
    n_trunk = block_count - n_mtp
    if n_trunk <= 0:
        raise ValueError(f"invalid trunk layer count: block_count={block_count}, nextn={n_mtp}")
    return n_trunk, n_mtp


def pack_qwen4(
    gguf_input: pathlib.Path,
    out_dir: pathlib.Path,
    force: bool = False,
    *,
    source_sha256: list[str] | None = None,
) -> dict[str, Any]:
    shard1 = resolve_shard1(gguf_input)
    shards = discover_shards(shard1)
    source_sig = [_source_signature(p) for p in shards]
    if source_sha256 is not None:
        if len(source_sha256) != len(shards) or any(not re.fullmatch(r"[0-9a-fA-F]{64}", s) for s in source_sha256):
            raise ValueError("provide one SHA-256 digest per source shard, in shard order")
        for path, want in zip(shards, source_sha256):
            with path.open("rb") as stream:
                got = hashlib.file_digest(stream, "sha256").hexdigest()
            if got != want.lower():
                raise ValueError(f"{path.name}: SHA-256 mismatch (got {got})")
    files = [G.GGUFFile(p) for p in shards]
    validate_shards(files)
    g0 = files[0]
    n_trunk, n_mtp = infer_trunk_layers(g0.metadata)

    ple_name = "per_layer_token_embd.weight"
    ple = next(((g.path, t) for g in files for t in g.tensors if t.name == ple_name), None)
    meta = g0.metadata
    if meta.get("qwen4exp.ple.layers"):
        width = meta["qwen4exp.embedding_length_per_layer_input"]
        ends = [offset + vocab for offset, vocab in zip(meta["qwen4exp.ple.head_offsets"],
                                                         meta["qwen4exp.ple.head_vocab_sizes"], strict=True)]
        if ple is None or len(ple[1].shape) != 2 or ple[1].shape[0] != width or ple[1].shape[1] < max(ends):
            raise ValueError(f"{shard1.name}: missing or malformed {ple_name}")
    expert_links = {path: f"source-shard{i}.gguf" for i, path in enumerate(shards, 1)}
    link_targets = {name: path for path, name in expert_links.items()}
    ple_link_name = "source-shard2-ple.gguf" if ple else None
    if ple:
        link_targets[ple_link_name] = ple[0]

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "pack_manifest.json"
    if not force and manifest_path.is_file() and (out_dir / "native_experts.txt").is_file():
        try:
            old = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (
                old.get("schema") == 2
                and old.get("source_shards") == source_sig
                and (out_dir / "trunk-native.gguf").is_file()
                and (out_dir / "dense.bin").is_file()
                and (out_dir / "index.txt").is_file()
                and (out_dir / "profile.bin").is_file()
                and (out_dir / "conversions.json").is_file()
                and all((out_dir / name).is_symlink() and (out_dir / name).readlink() == path
                        for name, path in link_targets.items())
            ):
                print(f"qwen4_pack: up-to-date pack at {out_dir} (use --force to rebuild)")
                return old
        except (OSError, ValueError):
            pass

    mms = [np.memmap(p, dtype=np.uint8, mode="r") for p in shards]
    where: dict[str, tuple[G.GGUFFile, G.TensorInfo, np.memmap, pathlib.Path]] = {}
    for p, g, mm in zip(shards, files, mms):
        for t in g.tensors:
            where[t.name] = (g, t, mm, p)

    # Collect logical trunk tensors (excluding blk.>=n_trunk, experts, and PLE table)
    native_gguf_tensors: list[tuple[str, list[int], int, np.ndarray]] = []
    index_rows: list[list[str]] = []
    conversion_records: list[dict[str, Any]] = []
    skipped_mtp: list[str] = []
    dense_at = 0
    served_native = 0

    def raw_slice(g: G.GGUFFile, t: G.TensorInfo, mm: np.memmap) -> np.ndarray:
        n = t.expected_bytes()
        assert n is not None
        return mm[g.data_start + t.offset : g.data_start + t.offset + n]

    dense_tmp = out_dir / "dense.bin.tmp"
    with dense_tmp.open("wb") as fo_dense:
        def emit_tensor(
            name: str,
            shape: list[int],
            type_id: int,
            type_name: str,
            raw: np.ndarray,
            src_shard: pathlib.Path,
            split_from: str | None = None,
        ) -> None:
            nonlocal dense_at, served_native
            ne0 = int(shape[0])
            ne1 = int(shape[1]) if len(shape) > 1 else 0
            form = form_of(name)
            is_native = type_name not in FLOAT_TYPES and (
                form is None or (name == "blk.1.ple_key.weight" and type_name in NATIVE_PLE_KEY)
            )
            if is_native:
                served_native += 1
                native_gguf_tensors.append((name, [int(d) for d in shape], type_id, raw))
                index_rows.append(
                    [name, "0", "0", "0", "0", "0", "0", str(ne0), str(ne1), "8", "0", "32"] + ["0"] * 7
                )
                if split_from is not None:
                    conversion_records.append(
                        {
                            "name": name,
                            "split_from": split_from,
                            "shard": src_shard.name,
                            "src_type": type_name,
                            "dst_type": type_name,
                            "method": "bit-exact row slice into trunk-native.gguf",
                            "exact": True,
                            "max_abs_err": 0.0,
                        }
                    )
                return

            kind, data, dst_bytes, rec = convert_to_engine_form(name, type_name, raw)
            if rec is not None or split_from is not None:
                entry = {
                    "name": name,
                    "shard": src_shard.name,
                    **(rec or {"src_type": type_name, "dst_type": type_name, "method": "verbatim", "exact": True, "max_abs_err": 0.0}),
                }
                if split_from is not None:
                    entry["split_from"] = split_from
                conversion_records.append(entry)

            index_rows.append(
                [
                    name,
                    "0",
                    kind,
                    str(dense_at),
                    str(len(data)),
                    "0",
                    str(dst_bytes),
                    str(ne0),
                    str(ne1),
                    "0",
                    "0",
                    "1",
                ]
                + ["0"] * 7
            )
            fo_dense.write(data)
            pad = (-len(data)) % ALIGN
            if pad:
                fo_dense.write(b"\0" * pad)
            dense_at += len(data) + pad

        for name, (g, t, mm, p) in where.items():
            if name in NOT_IN_PACK:
                continue
            m_blk = BLK_RE.match(name)
            if m_blk:
                layer = int(m_blk.group(1))
                suffix = m_blk.group(2)
                if layer >= n_trunk:
                    skipped_mtp.append(name)
                    continue
                if suffix.endswith("_exps.weight"):
                    continue
                if suffix in FUSED_SPLITS:
                    (suf_a, rows_a), (suf_b, rows_b) = FUSED_SPLITS[suffix]
                    raw = raw_slice(g, t, mm)
                    raw_a, raw_b = split_quant_rows(raw, t.shape, t.type_name, rows_a, rows_b)
                    ne0 = int(t.shape[0])
                    emit_tensor(f"blk.{layer}.{suf_a}", [ne0, rows_a], t.type_id, t.type_name, raw_a, p, split_from=name)
                    emit_tensor(f"blk.{layer}.{suf_b}", [ne0, rows_b], t.type_id, t.type_name, raw_b, p, split_from=name)
                    continue
            if len(t.shape) > 2:
                raise ValueError(f"unexpected >2D non-expert tensor {name}: shape={t.shape}")
            emit_tensor(name, t.shape, t.type_id, t.type_name, raw_slice(g, t, mm), p)

    # Write trunk-native.gguf (normalized 40-layer metadata + native tensors)
    raw_kv = read_raw_gguf_kv(shard1)
    trunk_kv = normalize_trunk_kv(raw_kv, n_trunk)
    trunk_gguf_path = out_dir / "trunk-native.gguf"

    # Build native_experts.txt (v3, trunk layers only; each tensor names its source shard)
    n_expert = int(where["blk.0.ffn_gate_inp.weight"][1].shape[1])
    exp_lines: list[str] = []
    exp_offset = 0
    for l in range(n_trunk):
        names = [f"blk.{l}.ffn_{r}_exps.weight" for r in ROLES]
        missing = [n for n in names if n not in where]
        if missing:
            raise ValueError(f"layer {l}: missing expert tensor(s) {missing}")
        ws = [where[n] for n in names]
        ts = [w[1] for w in ws]
        if any(len(t.shape) != 3 or int(t.shape[2]) != n_expert for t in ts):
            raise ValueError(f"layer {l}: expert tensor shape does not match n_expert={n_expert}")
        per = [int(t.expected_bytes()) // n_expert for t in ts]
        if per[0] != per[1] or ts[0].type_id != ts[1].type_id:
            raise ValueError(f"layer {l}: gate and up expert formats disagree")
        blob = per[0] + per[1] + per[2]
        abs_offs = [w[0].data_start + w[1].offset for w in ws]
        shard_cols = [expert_links[w[3]] for w in ws]
        shard_col = shard_cols[0] if len(set(shard_cols)) == 1 else ",".join(shard_cols)
        exp_lines.append(
            f"{l} {ts[0].type_id} {ts[2].type_id} {exp_offset} {blob} "
            f"{abs_offs[0]} {abs_offs[1]} {abs_offs[2]} {shard_col}\n"
        )
        exp_offset += blob * n_expert

    exp_header = (
        f"# strata native experts v3: layer gu_type d_type offset blob_bytes gate_off up_off down_off [shard] "
        f"(n_expert {n_expert}, total {exp_offset}; absolute offsets in the named source shard)\n"
    )

    # Finalize index.txt dst_off layout
    arena_at = 0
    for r in index_rows:
        r[5] = str(arena_at)
        arena_at += (int(r[6]) + ALIGN - 1) // ALIGN * ALIGN

    idx_tmp = out_dir / "index.txt.tmp"
    with idx_tmp.open("w", encoding="utf-8", newline="\n") as fo:
        fo.write(f"# strata pack index v3 -- generated by tools/qwen4_pack.py from {shard1.name}\n")
        fo.write(f"# align {ALIGN} pool {arena_at} tensors {len(index_rows)}\n")
        for r in index_rows:
            fo.write(" ".join(r) + "\n")

    conv_tmp = out_dir / "conversions.json.tmp"
    conv_tmp.write_text(
        json.dumps(
            {
                "schema": 1,
                "tool": "tools/qwen4_pack.py",
                "source_shards": source_sig,
                "n_trunk_layers": n_trunk,
                "n_mtp_layers_excluded": n_mtp,
                "tensors": conversion_records,
            },
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )

    if source_sig != [_source_signature(p) for p in shards]:
        raise ValueError("source shards changed during pack")
    # Replace the source links before publishing the expert table that references them.
    (out_dir / "native_experts.txt").unlink(missing_ok=True)
    write_gguf_v3(trunk_gguf_path, trunk_kv, native_gguf_tensors, g0.alignment)
    for name, path in link_targets.items():
        link = out_dir / name
        tmp = link.with_suffix(".gguf.tmp")
        tmp.unlink(missing_ok=True)
        tmp.symlink_to(path)
        tmp.replace(link)
    dense_tmp.replace(out_dir / "dense.bin")
    idx_tmp.replace(out_dir / "index.txt")
    conv_tmp.replace(out_dir / "conversions.json")

    exp_tmp = out_dir / "native_experts.txt.tmp"
    exp_tmp.write_text(exp_header + "".join(exp_lines), encoding="utf-8", newline="\n")

    # Write a uniform round-robin STRP v1 expert profile covering all (layer, expert) pairs
    # so --spec and --layer-split work out of the box without a separate calibration pass.
    prof_path = out_dir / "profile.bin"
    write_uniform_profile(prof_path, n_trunk, n_expert)

    manifest = {
        "schema": 2,
        "tool": "tools/qwen4_pack.py",
        "geometry": "q4_lite",
        "source_shards": source_sig,
        "n_trunk_layers": n_trunk,
        "n_mtp_layers_excluded": n_mtp,
        "mtp_tensors_excluded_count": len(skipped_mtp),
        "n_expert": n_expert,
        "trunk_native_gguf": trunk_gguf_path.name,
        "trunk_native_gguf_bytes": trunk_gguf_path.stat().st_size,
        "dense_bin_bytes": (out_dir / "dense.bin").stat().st_size,
        "arena_pool_bytes": arena_at,
        "index_tensor_count": len(index_rows),
        "native_served_count": served_native,
        "ple_shard_symlink": ple_link_name,
        "experts_total_bytes": exp_offset,
    }
    man_tmp = out_dir / "pack_manifest.json.tmp"
    man_tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    man_tmp.replace(manifest_path)
    exp_tmp.replace(out_dir / "native_experts.txt")

    print(
        f"qwen4_pack: done -> {out_dir}\n"
        f"  trunk layers: {n_trunk} (excluded {n_mtp} MTP layer, {len(skipped_mtp)} tensors)\n"
        f"  trunk-native.gguf: {len(native_gguf_tensors)} tensors, {trunk_gguf_path.stat().st_size / 2**30:.2f} GiB\n"
        f"  dense.bin: {dense_at / 2**20:.1f} MiB, index.txt: {len(index_rows)} tensors ({served_native} native)\n"
        f"  native_experts.txt: {n_trunk} layers x {n_expert} experts ({exp_offset / 2**30:.2f} GiB, zero-copy from source shards)"
    )
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Pack Qwen4-35B-A3B fused GGUF for strata (q4_lite)")
    ap.add_argument(
        "--gguf",
        default="/home/kunweiz/models/Qwen4-35B-A3B-GGUF/UD-IQ2_M",
        help="Path to shard 1 GGUF or directory containing *-00001-of-*.gguf",
    )
    ap.add_argument(
        "--out",
        default=str(REPO_ROOT / "runtime" / "qwen4-35b-a3b" / "pack-q4lite"),
        help="Output pack directory (outside git repo)",
    )
    ap.add_argument("--force", action="store_true", help="Rebuild even if pack_manifest.json matches")
    ap.add_argument("--source-sha256", action="append", metavar="HEX",
                    help="Verify trusted SHA-256; repeat once per source shard, in shard order")
    args = ap.parse_args()
    pack_qwen4(pathlib.Path(args.gguf), pathlib.Path(args.out), force=args.force, source_sha256=args.source_sha256)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
