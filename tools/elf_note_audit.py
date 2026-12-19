#!/usr/bin/env python3
"""Extract and audit MTGPU ELF `.note` kernel records from object files.

Historical note payload shape (AGENTS.md §7.11.10): raw bytes contain the
marker ``MTGPU\\x00`` followed by a msgpack payload that decodes to a
structure carrying a ``kernels`` list under a ``mtgpu`` key.  Each kernel
record uses the dotted ELF field names ``.temp_reg_count`` /
``.shared_memory_size`` / ``.private_memory_size`` /
``.global_atomic_count`` (plus a name field).

This tool locates the marker, msgpack-decodes the following payload
(using the ``msgpack`` library when available, otherwise a built-in
minimal decoder), normalizes records with the same alias rules as
``features/grouped-moe/tests/musa_wave_cdm15d_u3_vgpr_red_test.py``
(``_extract_elf_kernel_records``), prints a per-file/per-kernel table,
optionally writes normalized JSON compatible with those consumers, and
with ``--audit`` applies the hard ELF thresholds:

* ``priv != 0``            -> violation (private-memory spill)
* ``smem > 3072``          -> violation (3 KiB 4-Cluster SMEM cliff)
* ``atom != 0``            -> violation (global atomics in hot kernels)
* VGPR over the cliff for the kernel's thread block (256T > 64,
  512T > 124, 128T > 128) -> reported + counted; kernels whose thread
  block cannot be inferred are reported as ``VGPR_UNKNOWN`` and are
  never judged against a blanket 64-VGPR limit.

``raw_keys`` (observation only): normalization retains each raw record's
original key set, and each object entry in --json plus the CLI table
summary print their sorted de-duplicated union.  ``raw_keys`` never
participates in PASS/FAIL, thresholds, or exit codes, and payload
thread-like keys are never read as a threads source.  ``threads``
defaults to ``infer_threads(name)`` and is unchanged when
``--threads-json`` is not given; an explicit sidecar file mapping
``{"<kernel name>": <threads>}`` (values restricted to {128, 256, 512})
overrides the inferred value for matching kernel names only, and any
sidecar load/validation failure is fail-closed (named stderr, exit 2,
same as every other load error) -- never a silent fallback to infer.

Fail-closed: missing marker, decode failure, missing required fields,
or no kernel records found all exit non-zero with the reason (and a
structural summary of whatever was decoded) on stderr.  An empty table
is never printed as a pass.
"""

import argparse
import json
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

MARKER = b"MTGPU\x00"

# MTGPU .note payloads in real mp_21 objects sit behind ELF note
# alignment padding: marker + 0x00 bytes (2 observed) + msgpack fixmap.
# A bare 0x00 decodes as positive fixint 0, so the offsets scanned here
# must stay zero-only and bounded; see _has_kernel_lists fail-closed gate.
MAX_NOTE_PADDING = 8

SMEM_CLIFF = 3072
# VGPR cliffs by thread-block size (see AGENTS.md §6.1/§7.12.8).
VGPR_CLIFF_BY_THREADS = {256: 64, 512: 124, 128: 128}

EXIT_OK = 0
EXIT_AUDIT_FAIL = 1
EXIT_ERROR = 2

# Alias rules, identical precedence to cdm15d `_extract_elf_kernel_records`.
_NAME_KEYS = ("name", ".name", "symbol")
_VGPR_KEYS = ("vgpr", "temp_reg_count", ".temp_reg_count")
_SMEM_KEYS = ("smem", "shared_memory_size", ".shared_memory_size")
_PRIV_KEYS = ("priv", "private_memory_size", ".private_memory_size")
_ATOM_KEYS = ("atom", "global_atomic_count", ".global_atomic_count")


class NoteError(Exception):
    """Raised for any fail-closed extraction/normalization problem."""


# ---------------------------------------------------------------------------
# Minimal built-in msgpack decoder (dict/list/str/int/bool/nil/float/bin/ext)
# ---------------------------------------------------------------------------

class _Decoder:
    def __init__(self, data: bytes, pos: int = 0):
        self.data = data
        self.pos = pos

    def _take(self, n: int) -> bytes:
        if n < 0 or self.pos + n > len(self.data):
            raise NoteError(
                f"truncated msgpack payload: wanted {n} bytes at offset "
                f"{self.pos}, only {len(self.data) - self.pos} remain")
        chunk = self.data[self.pos:self.pos + n]
        self.pos += n
        return chunk

    def _u8(self) -> int:
        return self._take(1)[0]

    def _u16(self) -> int:
        return struct.unpack(">H", self._take(2))[0]

    def _u32(self) -> int:
        return struct.unpack(">I", self._take(4))[0]

    def _u64(self) -> int:
        return struct.unpack(">Q", self._take(8))[0]

    def _i8(self) -> int:
        return struct.unpack(">b", self._take(1))[0]

    def _i16(self) -> int:
        return struct.unpack(">h", self._take(2))[0]

    def _i32(self) -> int:
        return struct.unpack(">i", self._take(4))[0]

    def _i64(self) -> int:
        return struct.unpack(">q", self._take(8))[0]

    def decode(self) -> Any:
        b = self._u8()
        if b <= 0x7F:                      # positive fixint
            return b
        if b >= 0xE0:                      # negative fixint
            return b - 256
        if 0x80 <= b <= 0x8F:              # fixmap
            return self._map(b & 0x0F)
        if 0x90 <= b <= 0x9F:              # fixarray
            return self._array(b & 0x0F)
        if 0xA0 <= b <= 0xBF:              # fixstr
            return self._str(b & 0x1F)
        if b == 0xC0:
            return None
        if b == 0xC2:
            return False
        if b == 0xC3:
            return True
        if b == 0xC4:
            return self._take(self._u8())
        if b == 0xC5:
            return self._take(self._u16())
        if b == 0xC6:
            return self._take(self._u32())
        if b == 0xC7:
            n = self._u8(); self._take(n + 1); return None
        if b == 0xC8:
            n = self._u16(); self._take(n + 1); return None
        if b == 0xC9:
            n = self._u32(); self._take(n + 1); return None
        if b == 0xCA:
            return struct.unpack(">f", self._take(4))[0]
        if b == 0xCB:
            return struct.unpack(">d", self._take(8))[0]
        if b == 0xCC:
            return self._u8()
        if b == 0xCD:
            return self._u16()
        if b == 0xCE:
            return self._u32()
        if b == 0xCF:
            return self._u64()
        if b == 0xD0:
            return self._i8()
        if b == 0xD1:
            return self._i16()
        if b == 0xD2:
            return self._i32()
        if b == 0xD3:
            return self._i64()
        if b == 0xD4:
            self._take(1); return self._take(self._u8())
        if b == 0xD5:
            self._take(1); return self._take(self._u16())
        if b == 0xD6:
            self._take(1); return self._take(self._u32())
        if b == 0xD7:
            self._take(1); return self._take(self._u64())
        if b == 0xD8:
            n = self._u8(); self._take(1); return self._take(n)
        if b == 0xD9:
            return self._str(self._u8())
        if b == 0xDA:
            return self._str(self._u16())
        if b == 0xDB:
            return self._str(self._u32())
        if b == 0xDC:
            return self._array(self._u16())
        if b == 0xDD:
            return self._array(self._u32())
        if b == 0xDE:
            return self._map(self._u16())
        if b == 0xDF:
            return self._map(self._u32())
        raise NoteError(f"unsupported msgpack type byte 0x{b:02x} at offset {self.pos - 1}")

    def _str(self, n: int) -> str:
        raw = self._take(n)
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise NoteError(f"msgpack str is not valid UTF-8: {exc}") from exc

    def _array(self, n: int) -> List[Any]:
        return [self.decode() for _ in range(n)]

    def _map(self, n: int) -> Dict[Any, Any]:
        out: Dict[Any, Any] = {}
        for _ in range(n):
            key = self.decode()
            out[key] = self.decode()
        return out


def decode_msgpack_payload(data: bytes, start: int) -> Any:
    """Decode one msgpack object at ``start``; prefer msgpack lib if present."""
    try:
        import msgpack  # type: ignore
    except ImportError:
        return _Decoder(data, start).decode()
    try:
        obj, _nxt = msgpack.unpackb(data[start:], raw=False, strict_map_key=False)
        return obj
    except Exception as exc:  # fall back to built-in for a precise error
        try:
            return _Decoder(data, start).decode()
        except NoteError:
            raise NoteError(f"msgpack decode failed: {exc}") from exc


def structure_summary(obj: Any, depth: int = 0) -> str:
    """One-line structural digest used in fail-closed error messages."""
    if depth > 3:
        return "..."
    if isinstance(obj, dict):
        keys = list(obj.keys())[:8]
        return "dict{" + ", ".join(
            f"{k!r}: {structure_summary(obj[k], depth + 1)}" for k in keys) + "}"
    if isinstance(obj, list):
        if not obj:
            return "list[]"
        return f"list[{len(obj)}]({structure_summary(obj[0], depth + 1)}, ...)"
    if isinstance(obj, str):
        return f"str({obj[:40]!r})"
    return f"{type(obj).__name__}({obj!r})"


# ---------------------------------------------------------------------------
# Extraction + normalization
# ---------------------------------------------------------------------------

def find_payload(data: bytes) -> int:
    """Return offset just past the MTGPU marker, or raise NoteError."""
    idx = data.find(MARKER)
    if idx < 0:
        # A marker missing its NUL is still a hard failure, just diagnosed.
        alt = data.find(b"MTGPU")
        hint = (" (found b'MTGPU' without trailing NUL; not the note marker)"
                if alt >= 0 else "")
        raise NoteError(f"no MTGPU\\x00 marker in {len(data)}-byte object{hint}")
    return idx + len(MARKER)


def extract_payload_object(data: bytes) -> Any:
    """Decode the msgpack payload after the marker, skipping 0x00 padding.

    Real mp_21 objects carry ELF note alignment zero bytes between the
    MTGPU marker and the msgpack fixmap; decoding the first 0x00 there
    yields int(0) and loses the record.  Scan skip 0..MAX_NOTE_PADDING
    but only across a run of 0x00 bytes, return the first offset that
    decodes to a payload carrying kernel lists (see _has_kernel_lists),
    and fail closed with a per-offset summary otherwise.  A lone int(0)
    payload therefore still fails closed via normalize_kernels.
    """
    start = find_payload(data)
    if start >= len(data):
        raise NoteError("MTGPU\\x00 marker present but no payload follows it")
    failures: List[str] = []
    for skip in range(MAX_NOTE_PADDING + 1):
        offset = start + skip
        if offset > len(data):
            break
        if skip > 0 and data[offset - 1] != 0x00:
            break  # padding run ended; larger offsets are not padding skips
        if offset >= len(data):
            failures.append(f"+{skip}: no bytes remain")
            break
        try:
            obj = decode_msgpack_payload(data, offset)
        except NoteError as exc:
            failures.append(f"+{skip}: {exc}")
            continue
        if _has_kernel_lists(obj):
            return obj
        failures.append(
            f"+{skip}: no kernel records, structure: {structure_summary(obj)}")
    raise NoteError(
        "decoded payload contains no kernel records at any padding "
        f"offset 0..{MAX_NOTE_PADDING} after MTGPU\\x00 marker; "
        + "; ".join(failures))


def _has_kernel_lists(obj: Any) -> bool:
    """True iff ``_collect_kernel_lists`` would find at least one record.

    Mirror of the collector used by ``normalize_kernels``, so a padding
    offset is only accepted when the decoded object genuinely carries
    kernel records; a lone int(0) (padding byte) is rejected.
    """
    collected: List[Any] = []
    _collect_kernel_lists(obj, collected)
    return bool(collected)


def _collect_kernel_lists(obj: Any, out: List[Any]) -> None:
    if isinstance(obj, dict):
        kernels = obj.get("kernels")
        if isinstance(kernels, list):
            out.extend(kernels)
            return
        for value in obj.values():
            _collect_kernel_lists(value, out)
    elif isinstance(obj, list):
        # A bare list of records (cdm15d raw-list shape).
        if obj and all(isinstance(x, dict) for x in obj):
            out.extend(obj)


def _pick(rec: Dict[str, Any], keys: Tuple[str, ...]) -> Any:
    for key in keys:
        if key in rec and rec[key] is not None:
            return rec[key]
    return None


def _pick_name(rec: Dict[str, Any]) -> str:
    """First non-empty name alias; empty string counts as missing.

    Matches the consumer's ``or``-chain fallback (cdm15d
    ``_extract_elf_kernel_records``): ``name:""`` must not shadow a
    valid ``.name``/``symbol``.  Name-only: numeric fields keep using
    ``_pick``, so a legitimate ``0`` is never swallowed by truthiness.
    """
    for key in _NAME_KEYS:
        value = rec.get(key)
        if value is None:
            continue
        name = str(value)
        if name:
            return name
    return ""


def _as_int(value: Any, field: str, rec_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise NoteError(
            f"kernel {rec_name!r}: field {field} is not numeric: {value!r}")
    return int(value)


def load_threads_sidecar(path: Path) -> Dict[str, int]:
    """Load and fully validate a ``--threads-json`` sidecar (fail-closed).

    Shape is a flat JSON object ``{"<kernel name>": <int threads>, ...}``;
    every value must be an int (never bool/float/str) in {128, 256, 512}.
    Any problem raises NoteError naming the offender; the caller maps
    that to exit 2.  An empty object is valid (a no-op override table).
    """
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise NoteError(f"--threads-json {path}: cannot read sidecar: {exc}")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise NoteError(f"--threads-json {path}: invalid JSON: {exc}")
    if not isinstance(data, dict):
        raise NoteError(
            f"--threads-json {path}: sidecar must be a JSON object mapping "
            f"kernel name -> threads, got {type(data).__name__}")
    valid = set(VGPR_CLIFF_BY_THREADS)
    for key, value in data.items():
        if not isinstance(key, str) or not key:
            raise NoteError(
                f"--threads-json {path}: kernel name key must be a non-empty "
                f"string, got {key!r}")
        if isinstance(value, bool) or not isinstance(value, int):
            raise NoteError(
                f"--threads-json {path}: threads for {key!r} must be an int, "
                f"got {value!r} ({type(value).__name__})")
        if value not in valid:
            raise NoteError(
                f"--threads-json {path}: threads for {key!r} is {value}, "
                f"must be one of {sorted(valid)}")
    return dict(data)


def normalize_kernels(
        obj: Any,
        threads_sidecar: Optional[Dict[str, int]] = None,
) -> List[Dict[str, Any]]:
    """Normalize any decoded dict/list shape into canonical kernel records.

    Required fields (fail-closed if absent): name, vgpr, smem.
    ``priv``/``atom`` default to 0 exactly as in cdm15d's extractor.
    Each record also retains its original key set as ``raw_keys``
    (sorted, observation only; never used for threads or judgement).
    ``threads_sidecar`` (explicit launch-point table, default None =
    current behavior verbatim) overrides ``infer_threads(name)`` only
    for exact-name matches; non-matches keep the inferred value.
    Payload thread-like keys are never consulted either way.
    """
    raw_list: List[Any] = []
    _collect_kernel_lists(obj, raw_list)
    if not raw_list:
        raise NoteError(
            "decoded payload contains no kernel records; structure: "
            + structure_summary(obj))

    norm: List[Dict[str, Any]] = []
    for i, rec in enumerate(raw_list):
        if not isinstance(rec, dict):
            raise NoteError(
                f"kernel record #{i} is not a dict: {structure_summary(rec)}")
        record_raw_keys = sorted({str(k) for k in rec.keys()})
        name = _pick_name(rec)
        if not name:
            raise NoteError(
                f"kernel record #{i} has no name/symbol field: {structure_summary(rec)}")
        vgpr_v = _pick(rec, _VGPR_KEYS)
        if vgpr_v is None:
            raise NoteError(
                f"kernel {name!r}: missing vgpr field (looked for {_VGPR_KEYS})")
        smem_v = _pick(rec, _SMEM_KEYS)
        if smem_v is None:
            raise NoteError(
                f"kernel {name!r}: missing smem field (looked for {_SMEM_KEYS})")
        priv_v = _pick(rec, _PRIV_KEYS)
        atom_v = _pick(rec, _ATOM_KEYS)
        vgpr = _as_int(vgpr_v, "vgpr", name)
        smem = _as_int(smem_v, "smem", name)
        priv = _as_int(priv_v, "priv", name) if priv_v is not None else 0
        atom = _as_int(atom_v, "atom", name) if atom_v is not None else 0
        norm.append({
            "name": name,
            "vgpr": vgpr,
            "smem": smem,
            "priv": priv,
            "atom": atom,
            # Dotted ELF field aliases, kept so downstream consumers that
            # read `.temp_reg_count` etc. work unchanged.
            ".temp_reg_count": vgpr,
            ".shared_memory_size": smem,
            ".private_memory_size": priv,
            ".global_atomic_count": atom,
            # threads: explicit sidecar (if given) wins over name
            # inference, per exact kernel name; raw payload keys
            # (raw_keys) are observation only and never judged here.
            "threads": (threads_sidecar.get(name, infer_threads(name))
                        if threads_sidecar is not None
                        else infer_threads(name)),
            "raw_keys": record_raw_keys,
        })
    return norm


def extract_kernels(
        data: bytes,
        threads_sidecar: Optional[Dict[str, int]] = None,
) -> List[Dict[str, Any]]:
    return normalize_kernels(extract_payload_object(data),
                             threads_sidecar=threads_sidecar)


def raw_keys_union(records: List[Dict[str, Any]]) -> List[str]:
    """Sorted de-duplicated union of per-record raw key sets (observation
    only; never feeds thresholds, PASS/FAIL, or exit codes)."""
    return sorted({key for rec in records for key in rec.get("raw_keys", [])})


def infer_threads(name: str) -> Optional[int]:
    """Infer thread-block size from kernel-name hints; None = unknown."""
    low = name.lower()
    if "512t" in low or "_512" in low or "head32_512" in low:
        return 512
    if "256t" in low or "_256" in low:
        return 256
    if "128t" in low or "_128" in low:
        return 128
    return None


def vgpr_cliff(threads: Optional[int]) -> Optional[int]:
    if threads is None:
        return None
    return VGPR_CLIFF_BY_THREADS.get(threads)


def audit_kernels(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Hard-threshold audit.  VGPR is judged per inferred thread block."""
    violations: List[Dict[str, Any]] = []
    vgpr_over: List[Dict[str, Any]] = []
    vgpr_unknown: List[str] = []
    for rec in records:
        if rec["priv"] != 0:
            violations.append({**rec, "rule": "PRIV_NONZERO"})
        if rec["smem"] > SMEM_CLIFF:
            violations.append({**rec, "rule": "SMEM_OVER_3072"})
        if rec["atom"] != 0:
            violations.append({**rec, "rule": "ATOM_NONZERO"})
        cliff = vgpr_cliff(rec.get("threads"))
        if cliff is None:
            vgpr_unknown.append(rec["name"])
        elif rec["vgpr"] > cliff:
            vgpr_over.append({**rec, "cliff": cliff})
    return {
        "violations": violations,
        "vgpr_over_cliff": vgpr_over,
        "vgpr_unknown": vgpr_unknown,
        "failed": bool(violations or vgpr_over),
    }


def short_object_name(path: Path) -> str:
    """'decode.cu.o' -> 'decode'; 'saw4.hip.o' -> 'saw4'; 'x.o' -> 'x'."""
    name = path.name
    for suffix in (".o", ".obj"):
        if name.endswith(suffix):
            name = name[:-len(suffix)]
            break
    for suffix in (".hip", ".cu", ".cpp", ".cc", ".c"):
        if name.endswith(suffix):
            name = name[:-len(suffix)]
            break
    return name or path.name


def summarize(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    vgprs = [r["vgpr"] for r in records]
    return {
        "count": len(records),
        "priv_nonzero": sum(1 for r in records if r["priv"] != 0),
        "smem_over_3072": sum(1 for r in records if r["smem"] > SMEM_CLIFF),
        "atom_nonzero": sum(1 for r in records if r["atom"] != 0),
        "vgpr_min": min(vgprs) if vgprs else None,
        "vgpr_max": max(vgprs) if vgprs else None,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _print_table(label: str, records: List[Dict[str, Any]],
                 raw_keys: Optional[List[str]] = None) -> None:
    print(f"== {label}: {len(records)} kernel(s) ==")
    print(f"{'name':<72} {'vgpr':>6} {'smem':>6} {'priv':>6} {'atom':>6} {'thr':>5}")
    for r in records:
        thr = str(r["threads"]) if r.get("threads") else "?"
        print(f"{r['name']:<72} {r['vgpr']:>6} {r['smem']:>6} "
              f"{r['priv']:>6} {r['atom']:>6} {thr:>5}")
    if raw_keys is None:
        raw_keys = raw_keys_union(records)
    s = summarize(records)
    print(f"summary: count={s['count']} priv!=0:{s['priv_nonzero']} "
          f"smem>3072:{s['smem_over_3072']} atom!=0:{s['atom_nonzero']} "
          f"vgpr[{s['vgpr_min']}..{s['vgpr_max']}] raw_keys={raw_keys}")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extract/audit MTGPU ELF .note kernel records from .o files.")
    parser.add_argument("objects", nargs="+", help="object files (.o) to audit")
    parser.add_argument("--json", dest="json_out", default=None,
                        help="write normalized JSON keyed by short object name")
    parser.add_argument("--audit", action="store_true",
                        help="apply hard thresholds (priv!=0, smem>3072, atom!=0, "
                             "per-thread-block VGPR cliffs); exit 1 on any violation")
    parser.add_argument("--threads-json", dest="threads_json", default=None,
                        help="explicit sidecar JSON {kernel name: threads} "
                             "(threads in {128,256,512}); overrides infer_threads "
                             "for matching names only; load failure exits 2")
    args = parser.parse_args(argv)

    threads_sidecar: Optional[Dict[str, int]] = None
    if args.threads_json is not None:
        try:
            threads_sidecar = load_threads_sidecar(Path(args.threads_json))
        except NoteError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return EXIT_ERROR

    json_data: Dict[str, Any] = {}
    had_error = False
    audit_failed = False

    for obj_path in args.objects:
        path = Path(obj_path)
        label = short_object_name(path)
        try:
            data = path.read_bytes()
        except OSError as exc:
            print(f"error: cannot read {path}: {exc}", file=sys.stderr)
            had_error = True
            continue
        try:
            records = extract_kernels(data, threads_sidecar=threads_sidecar)
        except NoteError as exc:
            print(f"error: {path}: {exc}", file=sys.stderr)
            had_error = True
            continue

        object_raw_keys = raw_keys_union(records)
        _print_table(f"{path} [{label}]", records, object_raw_keys)
        entry: Dict[str, Any] = {
            "kernels": records,
            "summary": summarize(records),
            "raw_keys": object_raw_keys,
        }
        if args.audit:
            audit = audit_kernels(records)
            entry["audit"] = {
                "failed": audit["failed"],
                "violations": audit["violations"],
                "vgpr_over_cliff": audit["vgpr_over_cliff"],
                "vgpr_unknown": audit["vgpr_unknown"],
            }
            for v in audit["violations"]:
                print(f"AUDIT_FAIL {v['rule']}: {v['name']} "
                      f"vgpr={v['vgpr']} smem={v['smem']} priv={v['priv']} atom={v['atom']}")
            for v in audit["vgpr_over_cliff"]:
                print(f"AUDIT_VGPR_CLIFF: {v['name']} vgpr={v['vgpr']} > "
                      f"{v['cliff']} ({v['threads']}T cliff)")
            for name in audit["vgpr_unknown"]:
                print(f"VGPR_UNKNOWN: {name} (thread block not inferable; not judged)")
            if audit["failed"]:
                audit_failed = True
        json_data[label] = entry

    if args.json_out:
        try:
            Path(args.json_out).write_text(
                json.dumps(json_data, indent=2, sort_keys=True) + "\n",
                encoding="utf-8")
        except OSError as exc:
            print(f"error: cannot write --json {args.json_out}: {exc}", file=sys.stderr)
            had_error = True

    if had_error:
        return EXIT_ERROR
    if args.audit and audit_failed:
        return EXIT_AUDIT_FAIL
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
