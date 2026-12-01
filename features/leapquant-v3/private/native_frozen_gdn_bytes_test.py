import struct
import unittest
import native_frozen_gdn_bytes as n
import fixed_input_host_driver_test as host_test


class LayoutTest(unittest.TestCase):
    def test_layout_and_truncation(self):
        host_test.HostReplayTest.setUpClass()
        t=host_test.HostReplayTest()
        self.assertEqual(len(n.pack(t.spec,t.raw)),4*737024)
        def record(lo,hi):
            return n.host.past_plane(t.raw["proj"],hi)+bytes(n.host.MATRIX_BYTES+(hi-lo)*4096*4)
        full=record(0,57)+record(0,19)+record(19,57)
        self.assertTrue(n.compare(t.spec,t.raw,full)["exact"])
        with self.assertRaisesRegex(ValueError,"actual paired output"):
            n.compare(t.spec,t.raw,full[:-4])
        offset=len(record(0,57))+len(record(0,19))+n.host.PAST_BYTES
        diff=n.compare(t.spec,t.raw,full[:offset]+struct.pack("<f",1)+full[offset+4:])
        self.assertFalse(diff["exact"])
        self.assertEqual(diff["observed"]["B.s"]["changed_f32"],1)
        self.assertNotIn("pre_gate",diff["observed"])


    def test_endpoint_equality_masks_continuation_readout(self):
        host_test.HostReplayTest.setUpClass()
        t=host_test.HostReplayTest()
        # Dyadic scalar witness (one matrix component; not Sage numerics):
        # two continuations begin 0 vs 1 with identical frozen inputs/gates.
        # Row 19: d=1/2, beta=0, k=v=0 -> s'=s/2 and nonzero q sees it.
        # Row 20: d=0, beta=0 -> both s'=0; all later states stay zero.
        initial=1.0
        difference_at_19=0.5*initial
        final_difference=0.0*difference_at_19
        self.assertEqual(final_difference,0)
        channel=7
        def record(lo,hi,incoming=0.0,delta=None):
            st=struct.pack("<f",incoming)+bytes(n.host.MATRIX_BYTES-4)
            y=bytearray((hi-lo)*4096*4)
            if delta is not None:
                row,c,value=delta
                struct.pack_into("<f",y,((row-lo)*4096+c)*4,value)
            return n.host.past_plane(t.raw["proj"],hi)+st+y
        whole=record(0,57)
        first=record(0,19,initial)
        second=record(19,57,final_difference,(19,channel,difference_at_19))
        gate_pins={k:t.spec[k]["sha256"] for k in ("z","alpha","beta","dt","a")}
        result=n.compare(t.spec,t.raw,bytes(whole+first+second))
        self.assertTrue(result["observed"]["B.past"]["exact"])
        self.assertTrue(result["observed"]["B.s"]["exact"])
        self.assertFalse(result["exact"])
        before,after=result["readout_windows"]
        self.assertTrue(before["exact"])
        self.assertEqual(after["accepted"],[19,57])
        self.assertEqual((after["first_absolute_row"],after["first_readout_channel"]),(19,7))
        self.assertEqual(after["changed_f32"],1)
        self.assertEqual(after["max_abs"],0.5)

        # Distinct prefix mismatch localizes separately despite the same final pair.
        first_changed=record(0,19,initial,(3,29,0.25))
        both=n.compare(t.spec,t.raw,bytes(whole+first_changed+second))
        before,after=both["readout_windows"]
        self.assertEqual((before["first_absolute_row"],before["first_readout_channel"]),(3,29))
        self.assertEqual((after["first_absolute_row"],after["first_readout_channel"]),(19,7))
        self.assertEqual(both["observed"][n.OBSERVABLE]["first_f32"],3*4096+29)
        self.assertEqual(both["common_frozen_gate_input_sha256"],gate_pins)
        self.assertEqual({k:n.host.io.sha(t.raw[k]) for k in gate_pins},gate_pins)


if __name__=="__main__":
    unittest.main()
