#!/usr/bin/env python3
"""Validate canonical offline P1 short panel manifests; never opens a GPU or copies source data.

See P1-EVALUATION-PANEL.md. Manifest v1 shape is specified by validate_manifest.
Hash fields identify previously reviewed artifacts. Validation checks internal
consistency, not tokenizer/rendering provenance, license claims, split-registry
completeness, or the contents of external artifacts. Freeze the externally reviewed
canonical file's SHA-256 separately, before scoring, and verify against it.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from math import comb
from pathlib import Path, PurePosixPath
import re
import sys
import unicodedata

SCHEMA = "herd-p1-short-panel-v1"
ROW_VERSION = "p1-panel-row-v1"
UPSTREAM = "d62dfacbe185dfbb447e79c5fb1091ae189afc64"
VOCAB = 248320
NORMAL_VOCAB = 248044  # Pinned Sage token_type.json: later IDs are not NORMAL.
FORCED = 32
SCORED = 11
CELL_EPISODES = 10
BANDS = {"16-47": (16, 47, 16, 27), "48-71": (48, 71, 37, 51),
         "72-95": (72, 95, 61, 75), "96-127": (96, 127, 86, 96)}
DOMAINS = ("prose-qa", "code-trace", "structured", "retrieval", "multilingual")
CELLS = {(b, d) for b in BANDS for d in DOMAINS}
COUNTS = {"episodes": 200, "selected_rows": 2200, "all_rows_per_episode": 33,
          "forced_ids_per_episode": 32, "episodes_per_cell": 10, "vocab": VOCAB}
SPLITS = {"panel", "tuning", "regression", "sealed"}
TOKENIZER_FILES = {"tokenizer.json", "token_type.json", "vocab.json", "merges.txt"}
IDENTIFIER = re.compile(r"[a-z0-9][a-z0-9._-]{0,127}\Z")
SHA256 = re.compile(r"[0-9a-f]{64}\Z")
REV = re.compile(r"[0-9a-f]{40}\Z")


def fail(field: str, why: str) -> None:
    raise ValueError(f"{field}: {why}")


def obj(x, keys, field):
    if type(x) is not dict or x.keys() != set(keys):
        fail(field, f"requires exactly these fields: {', '.join(sorted(keys))}")
    return x


def text(x, field):
    if type(x) is not str or not x.strip() or any(ord(c) < 32 for c in x):
        fail(field, "expected nonempty single-line text")
    return x


def ident(x, field):
    if not IDENTIFIER.fullmatch(text(x, field)):
        fail(field, "expected lowercase ASCII identifier")
    return x


def digest_field(x, field, expr=SHA256):
    if not expr.fullmatch(text(x, field)):
        fail(field, "expected lowercase hexadecimal digest")
    return x


def integer(x, field, low=0, high=(1 << 64) - 1):
    if type(x) is not int or not low <= x <= high:
        fail(field, f"expected integer in [{low}, {high}]")
    return x


def canon(x):
    if type(x) is str:
        n = unicodedata.normalize("NFC", x)
        if n != x:
            fail("JSON", "text must already be NFC")
        x.encode("utf-8")  # Reject an escaped lone surrogate.
    elif type(x) is list:
        for val in x:
            canon(val)
    elif type(x) is dict:
        for key, val in x.items():
            if type(key) is not str:
                fail("JSON", "keys must be strings")
            canon(key)
            canon(val)
    elif type(x) not in (int, bool, type(None)):
        fail("JSON", "only JSON without floating-point values is allowed")


def canonical_bytes(x, *, trailing_lf=True):
    """Canonical v1 UTF-8; rejects non-NFC forms rather than rewriting evidence."""
    canon(x)
    return (json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                       allow_nan=False) + ("\n" if trailing_lf else "")).encode("utf-8")


def normalized_text_digest(x: str) -> str:
    """Dedup key only: never use the transformed text for tokenization."""
    if type(x) is not str:
        fail("dedup", "expected source text")
    key = " ".join(unicodedata.normalize("NFC", x).split())
    if not key:
        fail("dedup", "empty normalized text")
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def digest(x):
    return hashlib.sha256(canonical_bytes(x)).hexdigest()


def decode(text_: bytes):
    def pairs(keys_values):
        result = {}
        for key, value in keys_values:
            if key in result:
                fail("JSON", f"duplicate key {key!r}")
            result[key] = value
        return result

    def bad_real(value):
        fail("JSON", f"non-integer number {value!r}")

    return json.loads(text_.decode("utf-8"), object_pairs_hook=pairs,
                      parse_float=bad_real, parse_constant=bad_real)


def select_rows(seed: int, episode_id: str, band: str, prompt_length: int) -> list[int]:
    """Return the hash-ranked nonadjacent indices, in increasing order."""
    integer(seed, "selection seed")
    ident(episode_id, "episode ID")
    text(band, "band")
    if band not in BANDS:
        fail("band", "unknown consumed-prefix band")
    lo, hi, min_prompt, max_prompt = BANDS[band]
    integer(prompt_length, "prompt length", min_prompt, max_prompt)
    first, last = max(0, lo - prompt_length), min(FORCED - 1, hi - prompt_length)
    # Compress gaps by replacing row_i with row_i - first - i.
    n = last - first + 1 - (SCORED - 1)
    if n < SCORED:
        fail("row selection", "not enough eligible positions")
    seed_bytes = canonical_bytes([ROW_VERSION, seed, episode_id], trailing_lf=False)
    rank = int.from_bytes(hashlib.sha256(seed_bytes).digest(), "big") % comb(n, SCORED)
    selection = []
    cursor = 0
    for i in range(SCORED):
        need = SCORED - i - 1
        for j in range(cursor, n - need):
            size = comb(n - j - 1, need)
            if rank < size:
                selection.append(first + j + i)
                cursor = j + 1
                break
            rank -= size
    return selection


def relative_path(raw, field):
    text(raw, field)
    p = PurePosixPath(raw)
    if p.is_absolute() or raw != p.as_posix() or any(x in {".", ".."} for x in p.parts) or not p.parts or "\\" in raw:
        fail(field, "expected normalized relative POSIX path")
    return raw


def source_record(source, field):
    if type(source) is not dict:
        fail(field, "expected a provenance object")
    common = {"kind", "content_sha256", "license", "notice", "authorship"}
    kind = source.get("kind")
    if kind in ("upstream", "public"):
        obj(source, common | {"artifact", "revision", "byte_span"}, field)
        if kind == "upstream":
            relative_path(source["artifact"], field + ".artifact")
            if source["revision"] != UPSTREAM:
                fail(field, "upstream excerpt must identify the pinned revision")
        else:
            text(source["artifact"], field + ".artifact")
            digest_field(source["revision"], field + ".revision")
        span = source["byte_span"]
        if type(span) is not list or len(span) != 2:
            fail(field, "expected half-open byte_span [start,end]")
        integer(span[0], field + ".byte_span[0]")
        integer(span[1], field + ".byte_span[1]", span[0] + 1)
    elif kind == "generated":
        obj(source, common | {"generator", "generator_version", "generator_seed"}, field)
        ident(source["generator"], field + ".generator")
        digest_field(source["generator_version"], field + ".generator_version")
        integer(source["generator_seed"], field + ".generator_seed")
    else:
        fail(field, "source kind must be upstream, public, or generated")
    for key in ("license", "notice"):
        text(source[key], field + "." + key)
    if source["authorship"] not in ("human", "reference-computed"):
        fail(field, "continuation must be human or reference-computed")
    digest_field(source["content_sha256"], field + ".content_sha256")
    return source


def _token_ids(x, field, *, forced=False):
    if type(x) is not list or not x or (forced and len(x) != FORCED):
        fail(field, "expected token array (32 IDs for forced continuation)")
    for v in x:
        integer(v, field, 0, (NORMAL_VOCAB if forced else VOCAB) - 1)


def validate_manifest(m) -> dict:
    """Validate a complete v1 identity record, never a receipt or a partial shard."""
    canonical_bytes(m)
    obj(m, {"schema", "suite_id", "selection", "identities", "tokenizer", "arms",
            "counts", "split_registry", "native_repeat", "episodes", "analysis"}, "manifest")
    if m["schema"] != SCHEMA:
        fail("schema", "not the supported frozen short-panel version")
    ident(m["suite_id"], "suite ID")
    selection = obj(m["selection"], {"seed", "version"}, "selection")
    if selection["version"] != ROW_VERSION:
        fail("selection", "unknown row algorithm")
    seed = integer(selection["seed"], "selection.seed")
    ids = obj(m["identities"], {"executable_sha256", "model_sha256", "upstream_revision",
                               "overlay_revision", "overlay_sha256"}, "identities")
    if ids["upstream_revision"] != UPSTREAM:
        fail("identities.upstream_revision", "expected pinned upstream")
    digest_field(ids["overlay_revision"], "identities.overlay_revision", REV)
    for field in ("executable_sha256", "model_sha256", "overlay_sha256"):
        digest_field(ids[field], "identities." + field)

    tok = obj(m["tokenizer"], {"files", "template_sha256", "template_kwargs"}, "tokenizer")
    files = obj(tok["files"], TOKENIZER_FILES, "tokenizer.files")
    for name, hash_ in files.items():
        digest_field(hash_, "tokenizer.files." + name)
    digest_field(tok["template_sha256"], "tokenizer.template_sha256")
    if type(tok["template_kwargs"]) is not dict:
        fail("tokenizer.template_kwargs", "expected exact kwargs mapping")

    arms = obj(m["arms"], {"common", "control", "candidate"}, "arms")
    common = obj(arms["common"], {"batch", "graphs", "draft", "lookahead", "max_context",
                                  "gpu_experts", "expert_profile_sha256"}, "arms.common")
    for field, expected in {"batch": 0, "lookahead": 0, "max_context": 128,
                            "graphs": False, "draft": False}.items():
        if type(common[field]) is not type(expected) or common[field] != expected:
            fail("arms.common." + field, f"required value is {expected}")
    integer(common["gpu_experts"], "arms.common.gpu_experts", 1, 10240)
    if common["expert_profile_sha256"] is not None:
        digest_field(common["expert_profile_sha256"], "arms.common.expert_profile_sha256")
    ctrl = obj(arms["control"], {"owner"}, "arms.control")
    if ctrl["owner"] != "native-q8":
        fail("arms.control.owner", "required owner is native-q8")
    cand = obj(arms["candidate"], {"owner", "profile"}, "arms.candidate")
    if cand["owner"] != "saw":
        fail("arms.candidate.owner", "required owner is saw")
    ident(cand["profile"], "arms.candidate.profile")

    analysis = obj(m["analysis"], {"bootstrap_seed", "bootstrap_resamples", "top_k",
                                   "quantile_method"}, "analysis")
    integer(analysis["bootstrap_seed"], "analysis.bootstrap_seed")
    integer(analysis["bootstrap_resamples"], "analysis.bootstrap_resamples", 1, 1_000_000)
    top_k = analysis["top_k"]
    if type(top_k) is not list or not top_k:
        fail("analysis.top_k", "expected nonempty strictly increasing k values")
    for k in top_k:
        integer(k, "analysis.top_k", 1, VOCAB)
    if top_k != sorted(set(top_k)):
        fail("analysis.top_k", "expected strictly increasing k values")
    if analysis["quantile_method"] not in ("nearest-rank", "linear"):
        fail("analysis.quantile_method", "unknown quantile convention")

    counts = obj(m["counts"], COUNTS, "counts")
    for field, expected in COUNTS.items():
        integer(counts[field], "counts." + field, expected, expected)
    registry = obj(m["split_registry"], {"families", "sha256"}, "split_registry")
    families = registry["families"]
    if type(families) is not list or not families:
        fail("split_registry.families", "expected reviewed split reservations")
    if digest_field(registry["sha256"], "split_registry.sha256") != digest(families):
        fail("split_registry.sha256", "registry digest mismatch")
    split_by_family = {}
    for val in families:
        obj(val, {"family_id", "split"}, "split_registry.families[]")
        family = ident(val["family_id"], "split_registry.family_id")
        split = ident(val["split"], "split_registry.split")
        if family in split_by_family or split not in SPLITS:
            fail("split_registry.families", "duplicate family or unknown split")
        split_by_family[family] = split

    episodes = m["episodes"]
    if type(episodes) is not list or len(episodes) != COUNTS["episodes"]:
        fail("episodes", "exactly 200 ordered episodes required")
    seen = defaultdict(set)
    by_id = {}
    per_cell = Counter()
    multilingual = defaultdict(lambda: (set(), set()))
    spans = defaultdict(list)

    def unique(field, value):
        if value in seen[field]:
            fail(field, "duplicate episode evidence")
        seen[field].add(value)

    for i, ep in enumerate(episodes):
        at = f"episodes[{i}]"
        obj(ep, {"id", "band", "domain", "family_id", "split", "language", "script",
                 "source", "normalized_prompt_sha256", "normalized_continuation_sha256",
                 "prompt_ids", "forced_ids", "selected_rows"}, at)
        episode_id = ident(ep["id"], at + ".id")
        unique("episode IDs", episode_id)
        family = ident(ep["family_id"], at + ".family_id")
        if ep["split"] != "panel" or split_by_family.get(family) != "panel":
            fail(at, "family absent from panel split or reserved for another split")
        unique("families", family)
        band, domain = ident(ep["band"], at + ".band"), ident(ep["domain"], at + ".domain")
        cell = (band, domain)
        if cell not in CELLS:
            fail(at, "unknown band or domain")
        per_cell[cell] += 1
        by_id[episode_id] = cell
        language = ident(ep["language"], at + ".language")
        script = ident(ep["script"], at + ".script")
        if domain == "multilingual":
            multilingual[band][0].add(language)
            multilingual[band][1].add(script)
        for field in ("normalized_prompt_sha256", "normalized_continuation_sha256"):
            unique(field, digest_field(ep[field], at + "." + field))
        source = source_record(ep["source"], at + ".source")
        unique("source content SHA-256", source["content_sha256"])
        if source["kind"] != "generated":
            key = (source["kind"], source["artifact"], source["revision"])
            first, last = source["byte_span"]
            if any(first < high and low < last for low, high in spans[key]):
                fail(at + ".source.byte_span", "overlap with another episode's excerpt")
            spans[key].append((first, last))
        for field in ("prompt_ids", "forced_ids"):
            _token_ids(ep[field], at + "." + field, forced=field == "forced_ids")
        unique("prompt and forced ID arrays", (tuple(ep["prompt_ids"]), tuple(ep["forced_ids"])))
        rows = ep["selected_rows"]
        expected = select_rows(seed, episode_id, band, len(ep["prompt_ids"]))
        if type(rows) is not list or any(type(x) is not int for x in rows) or rows != expected:
            fail(at + ".selected_rows", "does not match frozen selector")
    if per_cell != {cell: CELL_EPISODES for cell in CELLS}:
        fail("episodes", "must contain exactly ten episodes per cell")
    for band, (langs, scripts) in multilingual.items():
        if len(langs) < 3 or len(scripts) < 2:
            fail("multilingual", f"{band} requires at least three languages and two scripts")
    repeat = m["native_repeat"]
    if type(repeat) is not list or not repeat:
        fail("native_repeat", "expected ordered preselected episode IDs")
    repeated, repeat_cells = set(), set()
    for ep_id in repeat:
        ident(ep_id, "native_repeat")
        if ep_id in repeated or ep_id not in by_id:
            fail("native_repeat", "duplicate or unknown episode")
        repeated.add(ep_id)
        repeat_cells.add(by_id[ep_id])
    if repeat_cells != CELLS:
        fail("native_repeat", "subset must cover every context/domain cell")
    return {"suite_id": m["suite_id"], "manifest_sha256": digest(m), **counts}


def verify_file(path: Path, expected_sha256: str | None = None) -> dict:
    # Bound I/O before parsing even when the input is not a trusted file.
    cap = 2 * 1024 * 1024
    with path.open("rb") as f:
        raw = f.read(cap + 1)
    if len(raw) > cap:
        fail("manifest", "exceeds 2 MiB admission bound")
    m = decode(raw)
    if canonical_bytes(m) != raw:
        fail("manifest", "expected exact canonical UTF-8 bytes with one trailing LF")
    result = validate_manifest(m)
    if expected_sha256 is not None and digest_field(expected_sha256, "expected SHA-256") != result["manifest_sha256"]:
        fail("manifest", "does not match separately frozen SHA-256")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    select = commands.add_parser("select", help="emit one deterministic row list")
    select.add_argument("seed", type=int)
    select.add_argument("episode_id")
    select.add_argument("band", choices=BANDS)
    select.add_argument("prompt_length", type=int)
    verify = commands.add_parser("verify", help="validate one complete canonical manifest")
    verify.add_argument("file", type=Path)
    verify.add_argument("--expected-sha256")
    args = parser.parse_args(argv)
    try:
        result = (verify_file(args.file, args.expected_sha256) if args.command == "verify"
                  else select_rows(args.seed, args.episode_id, args.band, args.prompt_length))
        sys.stdout.buffer.write(canonical_bytes(result))
        return 0
    except (OSError, ValueError, RecursionError) as exc:
        print(f"p1 panel manifest: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
