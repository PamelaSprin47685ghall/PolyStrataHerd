import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import p1_attempt_ledger as ledger
import p1_panel_manifest as panel
from p1_panel_manifest_test import sha, synthetic_manifest


class AttemptTest(unittest.TestCase):
    def setUp(self):
        self.manifest = synthetic_manifest()
        self.pin = panel.validate_manifest(self.manifest)["manifest_sha256"]
        self.ep, self.other = self.manifest["episodes"][:2]

    def attempt(self, ordinal, slot, kind=ledger.VERIFIED, episode=None):
        e = self.ep if episode is None else episode
        identifier = f"run-{ordinal}"
        return {
            "ordinal": ordinal, "attempt_number": slot, "attempt_id": identifier,
            "episode_id": e["id"], "episode_sha256": panel.digest(e),
            "plan_sha256": sha(e["id"] + " plan"), "status": kind,
            "evidence_sha256": sha(identifier + " result"),
            "arms": [
                {"arm_index": j, "role": role, "attempt_id": identifier, "episode_id": e["id"],
                 "evidence_sha256": sha("equal bytes are allowed")}
                for j, role in enumerate(ledger.ROLES)
                if kind == ledger.VERIFIED or j == 0
            ],
        }

    def raw(self, attempts):
        return panel.canonical_bytes({"schema": ledger.SCHEMA, "policy": ledger.POLICY,
                                      "manifest_sha256": self.pin, "attempts": attempts})

    def apply(self, attempts):
        raw = self.raw(attempts)
        return ledger.reconcile(self.manifest, self.pin, raw, hashlib.sha256(raw).hexdigest())

    def test_records_operational_failure_and_selects_deterministically(self):
        failed = self.attempt(0, 0, "terminated-incomplete")
        b = self.attempt(1, 0, episode=self.other)
        a = self.attempt(2, 1)
        report = self.apply([failed, b, a])
        self.assertFalse(report["formal_pass"])
        self.assertEqual([x["attempt_id"] for x in report["verified_pair_declarations"]],
                         ["run-2", "run-1"])
        self.assertEqual([x["status"] for x in report["operational_failures"]],
                         ["terminated-incomplete"])
        self.assertEqual(len(report["episodes_without_verified_pair"]), 198)

    def test_valid_pair_cannot_be_replaced_by_any_later_attempt(self):
        for later in (ledger.VERIFIED, "child-failed"):
            with self.subTest(later=later), self.assertRaisesRegex(ValueError, "retry after verified"):
                self.apply([self.attempt(0, 0), self.attempt(1, 1, later)])

    def test_rejects_quality_failure_as_retry_class(self):
        with self.assertRaisesRegex(ValueError, "unrecognized"):
            self.apply([self.attempt(0, 0, "quality-failed"), self.attempt(1, 1)])

    def test_rejects_missing_or_reordered_or_substituted_attempt(self):
        bad_cases = []
        origin = [self.attempt(0, 0, "child-failed"), self.attempt(1, 1)]
        for which, key, value in (
            (1, "ordinal", 2), (1, "attempt_number", 0), (1, "attempt_id", "run-0"),
            (1, "episode_id", self.other["id"]), (1, "plan_sha256", sha("other plan")),
        ):
            bad = copy.deepcopy(origin)
            bad[which][key] = value
            bad_cases.append(bad)
        for bad in [origin[1:], origin[::-1], *bad_cases]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.apply(bad)

    def test_rejects_wrong_role_parent_and_incomplete_verified(self):
        for change in (
            {"role": "candidate"}, {"arm_index": 1}, {"attempt_id": "run-1"},
            {"episode_id": self.other["id"]},
        ):
            a = self.attempt(0, 0)
            a["arms"][0].update(change)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "parent binding"):
                self.apply([a])
        a = self.attempt(0, 0)
        a["arms"].pop()
        with self.assertRaisesRegex(ValueError, "arm coverage"):
            self.apply([a])

    def test_cli_distinguishes_incomplete_and_invalid_ledgers(self):
        raw = self.raw([self.attempt(0, 0, "terminated-incomplete")])
        with tempfile.TemporaryDirectory() as folder:
            manifest, attempts = (Path(folder) / n for n in ("manifest.json", "attempts.json"))
            manifest.write_bytes(panel.canonical_bytes(self.manifest))
            attempts.write_bytes(raw)
            args = ["--manifest", str(manifest), "--manifest-sha256", self.pin,
                    "--ledger", str(attempts), "--ledger-sha256"]
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(ledger.main(args + [hashlib.sha256(raw).hexdigest()]), 1)
            report = json.loads(out.getvalue())
            self.assertEqual(len(report["episodes_without_verified_pair"]), 200)
            self.assertEqual(report["operational_failures"][0]["status"], "terminated-incomplete")
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(ledger.main(args + [sha("bad pin")]), 2)
            self.assertIn("external pin", err.getvalue())

    def test_require_external_pin_and_canonical_bytes(self):
        raw = self.raw([self.attempt(0, 0)])
        with self.assertRaisesRegex(ValueError, "external pin"):
            ledger.reconcile(self.manifest, self.pin, raw, sha("not this"))
        raw = b" " + raw
        with self.assertRaisesRegex(ValueError, "not canonical"):
            ledger.reconcile(self.manifest, self.pin, raw, hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    unittest.main()
