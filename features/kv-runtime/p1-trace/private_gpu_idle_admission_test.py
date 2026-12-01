"""No sensors, model, subprocess or GPU: deterministic one-shot CPU histories."""
from dataclasses import replace
import unittest

from private_gpu_idle_admission import Artifact, PairAdmission, Sample, Scope


class TestIdleAdmission(unittest.TestCase):
    scope = Scope("boot-A","gfx:PCl:0b:00.0",1,22,33)

    def setUp(self):
        self.g = PairAdmission(self.scope, ceiling=512, max_age_ns=6, expected_bytes=32)
        self.launched = []

    def start(self, role="native", t=3):
        d = self.g.observe(role,self.scope,Sample(self.scope,t,100),t)
        self.assertEqual(d.reason,"ready")
        self.assertTrue(self.g.launch(d.permit,self.scope,t,self.launched.append))
        self.assertFalse(self.g.launch(d.permit,self.scope,t,self.launched.append))

    def seal_native(self):
        self.start()
        self.assertTrue(self.g.child_exit("native",0,8))
        self.assertFalse(self.g.seal_output(Artifact("native",1,2,3,"a"*64)))
        self.assertTrue(self.g.seal_output(Artifact("native",1,2,32,"a"*64)))

    def test_exit_zero_busy_then_fresh_idle(self):
        self.seal_native()
        busy = self.g.observe("observer",self.scope,Sample(self.scope,9,512),9)
        self.assertEqual(busy.reason,"device-busy")
        self.assertFalse(self.g.launch(busy.permit,self.scope,9,self.launched.append))
        self.assertEqual(self.launched,["native"])
        self.assertIsNone(self.g.matching_outputs())
        self.assertEqual(self.g.observe("observer",self.scope,Sample(self.scope,9,0),9).reason,
                         "stale-or-invalid")
        self.start("observer",12)  # Externally scheduled later wake, not internal polling.
        self.assertTrue(self.g.child_exit("observer",0,14))
        self.assertFalse(self.g.seal_output(Artifact("observer",1,2,32,"a"*64)))
        self.assertIsNone(self.g.matching_outputs())
        self.assertTrue(self.g.seal_output(Artifact("observer",1,3,32,"a"*64)))
        self.assertEqual(tuple(a.role for a in self.g.matching_outputs()),("native","observer"))

    def test_post_exit_means_observed_after_exit(self):
        self.start()
        self.assertTrue(self.g.child_exit("native",0,8))
        self.assertEqual(self.g.observe("observer",self.scope,Sample(self.scope,9,0),9).reason,"state")
        self.assertTrue(self.g.seal_output(Artifact("native",1,2,32,"a"*64)))
        for t in (7,8,10):
            self.assertEqual(self.g.observe("observer",self.scope,Sample(self.scope,t,0),9).reason,
                             "stale-or-invalid")
        self.assertEqual(self.launched,["native"])
        self.assertIsNone(self.g.matching_outputs())

    def test_wrong_scope_expiry_and_permit_forgery(self):
        wrong = replace(self.scope,lock_epoch=34)
        self.assertEqual(self.g.observe("native",wrong,Sample(wrong,3,0),3).reason,"scope")
        self.assertEqual(self.g.observe("native",self.scope,Sample(wrong,3,0),3).reason,"scope")
        permit = self.g.observe("native",self.scope,Sample(self.scope,3,0),3).permit
        self.assertFalse(self.g.launch(replace(permit),self.scope,3,self.launched.append))
        self.assertFalse(self.g.launch(permit,self.scope,10,self.launched.append))
        self.assertFalse(self.g.launch(permit,self.scope,3,self.launched.append))
        self.assertFalse(self.launched)

    def test_partial_or_failed_never_pass(self):
        self.seal_native()
        self.start("observer",9)
        self.assertFalse(self.g.child_exit("observer",1,11))
        self.assertFalse(self.g.seal_output(Artifact("observer",1,3,32,"a"*64)))
        self.assertEqual(self.g.observe("observer",self.scope,Sample(self.scope,12,0),12).reason,"terminal")
        self.assertIsNone(self.g.matching_outputs())

    def test_different_bytes_cannot_pass(self):
        self.seal_native()
        self.start("observer",10)
        self.assertTrue(self.g.child_exit("observer",0,12))
        self.assertTrue(self.g.seal_output(Artifact("observer",1,3,32,"b"*64)))
        self.assertIsNone(self.g.matching_outputs())

if __name__ == "__main__":
    unittest.main()
