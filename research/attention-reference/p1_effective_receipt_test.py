import json
import unittest

import p1_effective_receipt as check


def stderr(role, *, placement="0123456789abcdef", count=9500, **changes):
    owner, profile = check.ARMS[role]
    record = check.COMMON | {"device": 0, "gpu_experts": 9500, "owner": owner,
                             "owner_profile": profile} | changes
    return (f"strata-poly: cache set {count} experts fnv {placement}\n"
            + check.MARKER + json.dumps(record) + "\n")


class EffectiveReceiptTest(unittest.TestCase):
    def pair(self, **changes):
        return check.verify_pair(stderr("control"), stderr("candidate", **changes), experts=9500)

    def test_matching_roles_and_effective_profile(self):
        self.assertEqual(self.pair()["candidate"]["expert_set_fnv64"], "0123456789abcdef")

    def test_input_intent_does_not_excuse_changed_effective_fields(self):
        for field, v in (("kv_grow", False), ("kv_resident", 16), ("window", 2),
                         ("graphs", True), ("batch", False), ("device", True),
                         ("gpu_experts", 9499), ("owner_profile", "native-replay")):
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, field):
                    self.pair(**{field: v})

    def test_expert_set_count_and_pairing(self):
        for changes in ({"placement": "0123456789abcdee"}, {"count": 9499}, {"device": 1}):
            with self.subTest(changes=changes):
                with self.assertRaises(ValueError):
                    self.pair(**changes)

    def test_missing_duplicate_or_copied_receipt_rejected(self):
        ctrl, cand = stderr("control"), stderr("candidate")
        for bad in ("", cand + cand, ctrl,
                    cand.replace('"window": 1', '"window": 1, "window": 1')):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    check.verify_pair(ctrl, bad, experts=9500)

    def test_fnv_is_not_full_inventory_sha(self):
        with self.assertRaisesRegex(ValueError, "full expert inventory"):
            check.verify_pair(stderr("control"), stderr("candidate"), experts=9500,
                              expert_profile_sha256="a"*64)


if __name__ == "__main__":
    unittest.main()
