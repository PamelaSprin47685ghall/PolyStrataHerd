import copy
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import p1_panel_manifest as p1


def sha(label):
    return hashlib.sha256(label.encode("ascii")).hexdigest()


def sha_for_utf8(label):
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def synthetic_manifest():
    """Schema exercise only, not real rendered, sourced or blind quality data."""
    families, native_repeat, episodes = [], [], []
    m = {
        "schema": p1.SCHEMA, "suite_id": "synthetic-validation",
        "selection": {"seed": 174, "version": p1.ROW_VERSION},
        "identities": {"model_sha256": sha("model"), "executable_sha256": sha("exec"),
                       "upstream_revision": p1.UPSTREAM, "overlay_revision": "a" * 40,
                       "overlay_sha256": sha("overlay")},
        "tokenizer": {"files": {n: sha(n) for n in p1.TOKENIZER_FILES},
                      "template_sha256": sha("template"),
                      "template_kwargs": {"add_generation_prompt": True}},
        "arms": {"control": {"owner": "native-q8"},
                 "candidate": {"owner": "saw", "profile": "example-future"},
                 "common": {"batch": 0, "graphs": False, "draft": False, "lookahead": 0,
                            "max_context": 128, "gpu_experts": 9500, "expert_profile_sha256": None}},
        "analysis": {"bootstrap_seed": 113, "bootstrap_resamples": 2_000, "top_k": [5, 10],
                     "quantile_method": "nearest-rank"},
        "counts": dict(p1.COUNTS), "native_repeat": native_repeat, "episodes": episodes,
    }
    for band, (_, _, p, _) in p1.BANDS.items():
        for domain in p1.DOMAINS:
            for j in range(p1.CELL_EPISODES):
                i, n = len(episodes), len(episodes) + 1
                case, family = f"case-{i}", f"family-{i}"
                families.append({"family_id": family, "split": "panel"})
                if j == 0:
                    native_repeat.append(case)
                lang, script = (("en", "latn"), ("zh", "hans"), ("el", "grek"))[j % 3]
                episodes.append({
                    "id": case, "band": band, "domain": domain, "family_id": family, "split": "panel",
                    "language": lang, "script": script,
                    "source": {"kind": "generated", "authorship": "human",
                               "generator": "synthetic", "generator_version": sha("generator"),
                               "generator_seed": n, "content_sha256": sha("payload" + case),
                               "license": "MIT", "notice": "Schema test"},
                    "normalized_prompt_sha256": sha("prompt" + case),
                    "normalized_continuation_sha256": sha("continuation" + case),
                    "prompt_ids": [n * 100 + k for k in range(p)],
                    "forced_ids": [n * 100 + k for k in range(32)],
                    "selected_rows": p1.select_rows(174, case, band, p),
                })
    families.append({"family_id": "reserved-heldout-opaque", "split": "sealed"})
    m["split_registry"] = {"sha256": p1.digest(families), "families": families}
    return m


class FrozenManifest(unittest.TestCase):
    def setUp(self):
        self.m = synthetic_manifest()

    def test_rank_agrees_with_enumeration(self):
        for band, p in (("16-47", 25), ("48-71", 39), ("72-95", 72), ("96-127", 96)):
            lo, hi, _, _ = p1.BANDS[band]
            first, last = max(0, lo - p), min(31, hi - p)
            compressed = list(itertools.combinations(range(first, last - 9), 11))
            for seed in (0, 7, 91, 174):
                rank = int.from_bytes(hashlib.sha256(
                    json.dumps(["p1-panel-row-v1", seed, "episode-25"],
                               separators=(",", ":")).encode()).digest(), "big")
                expected = [x + i for i, x in enumerate(compressed[rank % len(compressed)])]
                self.assertEqual(p1.select_rows(seed, "episode-25", band, p), expected)
        self.assertEqual(p1.select_rows(174, "p1-smoke", "48-71", 41),
                         [8, 10, 13, 15, 17, 19, 21, 23, 26, 28, 30])

    def test_selection_bounds_in_every_band(self):
        for band, (lo, hi, p0, p1_) in p1.BANDS.items():
            for p in range(p0, p1_ + 1):
                xs = p1.select_rows(8, "fixture", band, p)
                self.assertEqual(len(xs), 11)
                self.assertTrue(all(y - x >= 2 for x, y in zip(xs, xs[1:])))
                self.assertTrue(all(0 <= x <= 31 and lo <= p + x <= hi for x in xs))
        with self.assertRaisesRegex(ValueError, "prompt length"):
            p1.select_rows(1, "fixture", "96-127", 97)

    def test_canonical_digest_and_cli(self):
        raw = p1.canonical_bytes(self.m)
        digest = hashlib.sha256(raw).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.json"
            path.write_bytes(raw)
            cli = [sys.executable, p1.__file__, "verify", str(path), "--expected-sha256"]
            ok = subprocess.run(cli + [digest], capture_output=True)
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertEqual(json.loads(ok.stdout)["manifest_sha256"], digest)
            wrong = subprocess.run(cli + ["0" * 64], capture_output=True)
            self.assertEqual(wrong.returncode, 1)
            self.assertIn(b"separately frozen", wrong.stderr)
            path.write_bytes(raw[:-1])
            with self.assertRaisesRegex(ValueError, "trailing LF"):
                p1.verify_file(path)

    def test_reject_floats_duplicate_json_keys_and_non_nfc(self):
        for bad in (b'{"x":1,"x":2}', b'{"x":1.0}', b'{"x":NaN}'):
            with self.subTest(raw=bad), self.assertRaises(ValueError):
                p1.decode(bad)
        with self.assertRaisesRegex(ValueError, "NFC"):
            p1.canonical_bytes({"name": "cafe\u0301"})
        self.assertEqual(p1.canonical_bytes({"é": 2, "a": True}),
                         '{"a":true,"é":2}\n'.encode("utf-8"))

    def test_normalized_text_digest_is_only_a_dedup_key(self):
        self.assertEqual(p1.normalized_text_digest(" cafe\u0301\r\nx  "), sha_for_utf8("café x"))
        self.assertEqual(p1.normalized_text_digest("café x"), sha_for_utf8("café x"))
        self.assertNotEqual(p1.normalized_text_digest("Café x"), sha_for_utf8("café x"))
        with self.assertRaisesRegex(ValueError, "empty normalized"):
            p1.normalized_text_digest("  \t")

    def test_reject_bad_tokens_and_selected_rows(self):
        ep = self.m["episodes"][0]
        for token in (True, -1, 248044, 248046, 248320):
            with self.subTest(token=token), self.assertRaisesRegex(ValueError, "forced_ids"):
                original, ep["forced_ids"][1] = ep["forced_ids"][1], token
                try:
                    p1.validate_manifest(self.m)
                finally:
                    ep["forced_ids"][1] = original
        ep["selected_rows"] = list(reversed(ep["selected_rows"]))
        with self.assertRaisesRegex(ValueError, "frozen selector"):
            p1.validate_manifest(self.m)

    def test_reject_cross_split_duplicates_and_repeats(self):
        registry = self.m["split_registry"]
        duplicate = {"family_id": registry["families"][0]["family_id"], "split": "tuning"}
        registry["families"].append(duplicate)
        registry["sha256"] = p1.digest(registry["families"])
        with self.assertRaisesRegex(ValueError, "duplicate family"):
            p1.validate_manifest(self.m)
        registry["families"].pop()
        registry["families"][0]["split"] = "regression"
        registry["sha256"] = p1.digest(registry["families"])
        with self.assertRaisesRegex(ValueError, "another split"):
            p1.validate_manifest(self.m)

    def test_reject_duplicate_hashes_ids_and_overlapping_sources(self):
        m = self.m
        first, second = m["episodes"][:2]
        for key in ("id", "normalized_prompt_sha256", "normalized_continuation_sha256"):
            saved = second[key]
            second[key] = first[key]
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "duplicate"):
                p1.validate_manifest(m)
            second[key] = saved
        old_prompt, old_forced = second["prompt_ids"], second["forced_ids"]
        second["prompt_ids"], second["forced_ids"] = first["prompt_ids"], first["forced_ids"]
        with self.assertRaisesRegex(ValueError, "ID arrays"):
            p1.validate_manifest(m)
        second["prompt_ids"], second["forced_ids"] = old_prompt, old_forced
        attrs = {"kind": "upstream", "authorship": "human", "artifact": "docs/source.md",
                 "revision": p1.UPSTREAM, "license": "MIT", "notice": "Schema test"}
        first["source"] = attrs | {"content_sha256": sha("first"), "byte_span": [10, 20]}
        second["source"] = attrs | {"content_sha256": sha("second"), "byte_span": [19, 25]}
        with self.assertRaisesRegex(ValueError, "overlap"):
            p1.validate_manifest(m)
        second["source"]["byte_span"] = [20, 25]
        p1.validate_manifest(m)

    def test_cell_and_repeat_quotas(self):
        changed = copy.deepcopy(self.m)
        changed["episodes"][0]["domain"] = "code-trace"
        with self.assertRaisesRegex(ValueError, "ten episodes per cell"):
            p1.validate_manifest(changed)
        self.m["native_repeat"].pop()
        with self.assertRaisesRegex(ValueError, "every context/domain cell"):
            p1.validate_manifest(self.m)

    def test_variant_identity_arms_and_provenance_fail_closed(self):
        for mutate, reason in (
            (lambda m: m["arms"]["common"].update(batch=False), "arms.common.batch"),
            (lambda m: m["arms"]["common"].update(draft=True), "arms.common.draft"),
            (lambda m: m["identities"].update(upstream_revision="a" * 40), "pinned upstream"),
            (lambda m: m["episodes"][0]["source"].update(authorship="candidate"), "human or reference"),
            (lambda m: m["counts"].update(selected_rows=2199), "selected_rows"),
            (lambda m: m["analysis"].update(bootstrap_resamples=False), "bootstrap_resamples"),
            (lambda m: m["analysis"].update(top_k=[5, 5]), "strictly increasing"),
        ):
            with self.subTest(reason=reason):
                changed = copy.deepcopy(self.m)
                mutate(changed)
                with self.assertRaisesRegex(ValueError, reason):
                    p1.validate_manifest(changed)


if __name__ == "__main__":
    unittest.main()
