import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import p1_panel_manifest as panel
from p1_panel_manifest_test import sha, synthetic_manifest
import p1_panel_reconcile as scorer


def bundle_for(m):
    return {
        "schema": scorer.SCHEMA,
        "manifest_sha256": panel.validate_manifest(m)["manifest_sha256"],
        "identities": copy.deepcopy(m["identities"]),
        "episodes": [
            {"episode_id": ep["id"], "episode_sha256": panel.digest(ep),
             "selected_rows": ep["selected_rows"][:],
             "logits_sha256": {"control": sha("control-" + ep["id"]),
                               "candidate": sha("candidate-" + ep["id"])},
             "row_kl": [0.005] * 33, "row_top1_match": [True] * 33}
            for ep in m["episodes"]
        ],
    }


class TestOfflineReconcile(unittest.TestCase):
    def setUp(self):
        self.m = synthetic_manifest()
        self.bundle = bundle_for(self.m)
        self.pin = self.bundle["manifest_sha256"]

    def run_numeric(self):
        return scorer.reconcile(self.m, self.pin, self.bundle)

    def test_exact_quotas_and_no_formal_pass(self):
        out = self.run_numeric()
        self.assertTrue(out["declared_numeric_limits_met"])
        self.assertFalse(out["formal_pass"])
        self.assertEqual(out["overall"]["count"], 2200)
        self.assertEqual(len(out["by_episode"]), 200)
        self.assertTrue(all(x["count"] == 550 for x in out["by_band"].values()))
        self.assertTrue(all(x["count"] == 440 for x in out["by_domain"].values()))
        self.assertTrue(all(x["count"] == 110 for g in out["by_cell"].values() for x in g.values()))

    def test_subgroup_failure_despite_pooled_and_every_episode_passing(self):
        for r in self.bundle["episodes"][:6]:
            r["row_top1_match"][r["selected_rows"][0]] = False
        out = self.run_numeric()
        self.assertFalse(out["declared_numeric_limits_met"])
        self.assertEqual(out["overall"]["top1_matches"], 2194)
        self.assertFalse(out["overall"]["failed_limits"])
        cell_errors = [x["failed_limits"] for g in out["by_cell"].values() for x in g.values()
                       if x["failed_limits"]]
        self.assertEqual(cell_errors, [["top1"]])
        self.assertFalse(any(x["failed_limits"] for x in out["by_episode"].values()))

    def test_unselected_required_row_still_gates_episode(self):
        first = self.bundle["episodes"][0]
        self.assertNotIn(32, first["selected_rows"])
        first["row_kl"][32] = 0.11
        out = self.run_numeric()
        self.assertTrue("max_kl" in out["by_episode"][first["episode_id"]]["failed_limits"])
        self.assertFalse(out["overall"]["failed_limits"])
        self.assertFalse(out["declared_numeric_limits_met"])

    def test_missing_duplicate_swapped_and_bad_digest(self):
        b = self.bundle
        original = copy.deepcopy(b["episodes"])
        for operation, expected in (
                (lambda x: x.pop(), "exactly 200"),
                (lambda x: x.__setitem__(1, x[0]), "duplicate episode"),
                (lambda x: x.__setitem__(slice(0, 2), x[:2][::-1]), "order/identity"),
                (lambda x: x[0].__setitem__("episode_sha256", sha("wrong")), "episode digest"),
                (lambda x: x[0]["selected_rows"].reverse(), "selected row"),
                (lambda x: x[0]["row_top1_match"].__setitem__(0, 1), "boolean"),
                (lambda x: x[0]["row_kl"].__setitem__(0, float("inf")), "finite"),
        ):
            with self.subTest(expected=expected):
                b["episodes"] = copy.deepcopy(original)
                operation(b["episodes"])
                with self.assertRaisesRegex(ValueError, expected):
                    self.run_numeric()
        with self.assertRaisesRegex(ValueError, "separately frozen"):
            scorer.reconcile(self.m, sha("wrong-pin"), b)

    def test_cli_pinned_manifest_and_duplicate_json_keys(self):
        with tempfile.TemporaryDirectory() as d:
            manifest, receipts = (Path(d) / name for name in ("manifest.json", "receipts.json"))
            manifest.write_bytes(panel.canonical_bytes(self.m))
            receipts.write_text(json.dumps(self.bundle), encoding="utf-8")
            command = [sys.executable, scorer.__file__, "--manifest", str(manifest),
                       "--expected-sha256", self.pin, "--receipts", str(receipts)]
            result = subprocess.run(command, capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(json.loads(result.stdout)["formal_pass"])
            receipts.write_text('{"episodes":[],"episodes":[]}', encoding="utf-8")
            result = subprocess.run(command, capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("duplicate receipt JSON field", result.stderr)


if __name__ == "__main__":
    unittest.main()
