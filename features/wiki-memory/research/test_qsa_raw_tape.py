from io import BytesIO
import unittest

import numpy as np

from qsa_raw_tape import HEADER, MAGIC, read_tape


class TestNativeRawTape(unittest.TestCase):
    def record(self, layer, start, value, norm=1):
        a = np.array([[norm] * 4, [value] * 4], dtype="<f4")
        return HEADER.pack(MAGIC, layer, start, 1, 4, 4, 4, .1, 1e-5) + a.tobytes()

    def test_interleaved_native_layers(self):
        blob = b"".join(self.record(*x) for x in ((7, 0, 7), (3, 0, 3), (3, 1, 31), (7, 1, 71)))
        rows, norms, geometry = read_tape(BytesIO(blob), count=2, layers=[3, 7])
        np.testing.assert_array_equal(rows[:, :, 0], [[3, 31], [7, 71]])
        np.testing.assert_array_equal(norms, np.ones((2, 4)))
        self.assertEqual(geometry[:3], (4, 4, 4))

    def test_bad_tape_fails_closed(self):
        first = self.record(3, 0, 3)
        for suffix in (b"", b"bad", self.record(3, 0, 4), self.record(3, 1, 4, norm=2)):
            with self.subTest(suffix=suffix), self.assertRaises(ValueError):
                read_tape(BytesIO(first + suffix), count=2, layers=[3])


if __name__ == "__main__":
    unittest.main()
