import unittest

from harness import CUBLAS_DISCRIMINATOR_SHAPES
from m13_cublas_lab import a_bytes, b_bytes, decide, expected, sample_positions


def fake_lane(lane, tops):
    return {
        "lane": lane,
        "rows": [
            {"primary": True, "layout": "TN", "algo": 99, "discriminator_shape": True, "sampled_correct": True,
             "shape": list(shape), "ms": 2 * shape[0] * shape[1] * shape[2] / (tops * 1e9)}
            for shape in CUBLAS_DISCRIMINATOR_SHAPES
        ],
    }


class M13Test(unittest.TestCase):
    def test_patterns(self):
        self.assertEqual(len(a_bytes(16, 64, 1)), 16 * 64)
        self.assertEqual(len(a_bytes(16, 64, 0)), 16 * 64)
        self.assertEqual(len(b_bytes(64, 32)), 64 * 32)
        # TN physical: row i is constant row_value(i)
        self.assertEqual(a_bytes(8, 4, 1)[4:8], bytes([(-2) & 0xFF]) * 4)
        self.assertEqual(expected(0, 0, 100), 100 * -3 * -2)

    def test_sample_positions_cover_corners(self):
        pos = sample_positions(8192, 12288)
        self.assertIn((0, 0), pos)
        self.assertIn((8191, 12287), pos)
        self.assertLessEqual(len(pos), 4096)

    def test_decision_thresholds(self):
        self.assertEqual(decide([fake_lane(i, 47.0) for i in range(4)])["verdict"],
                         "occupancy_hypothesis_survives")
        self.assertEqual(decide([fake_lane(i, 33.0) for i in range(4)])["verdict"],
                         "same_ceiling_do_not_write_kernel")
        self.assertEqual(decide([fake_lane(i, 38.0) for i in range(4)])["verdict"],
                         "inconclusive")
        with self.assertRaises(ValueError):
            decide([{"lane": 0, "rows": []}])


if __name__ == "__main__":
    unittest.main()
