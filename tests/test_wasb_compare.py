import unittest

import numpy as np

from evaluation.wasb_compare import compare, gate, native, peak, status, triplet


class WasbTest(unittest.TestCase):
    def test_temporal(self):
        self.assertEqual(triplet(3, list(range(6)), 1), [3, 4, 5])
        for j, t in [(1, [0, 1, 2, 3]), (0, [0, 1]), (0, [0, 1, 3])]:
            with self.assertRaises(ValueError):
                triplet(j, t, 1)

    def test_peak(self):
        hm = np.full((288, 512), .5, dtype=np.float32)
        self.assertIsNone(peak(hm))
        hm[10, 2:4] = .75
        hm[19, 10] = .99
        self.assertEqual(peak(hm), [9.375, 37.5])

    def test_tiles(self):
        a = np.zeros((9, 1, 7))
        a[:, 0] = [3, 4, 2, 2, 1, .419, 0]
        a[0, 0, 5] = 1
        regions = [(640, 440, 640)]*9
        self.assertIsNone(native(a, regions))
        a[3, 0, 5] = .42
        self.assertEqual(native(a, regions), [643, 444])

    def test_paired(self):
        a = dict(state="partial", target=[0, 0], native=[16, 0], wasb=[17, 0])
        b = dict(state="absent", native=None, wasb=[0, 0])
        m = compare([a, b], 16)
        self.assertEqual((m["lost"], m["wasb"]["fp"], m["wasb"]["fn"]), (1, 2, 1))
        self.assertEqual(compare([a], 32)["wasb"]["tp"], 1)
        with self.assertRaises(ValueError):
            status(dict(b, state="occluded"), "native", 16)

    def test_fixed_gates(self):
        for tp, fp, alarms, expected in [(33, 8, 1, True), (32, 0, 0, False),
                                          (33, 9, 1, False), (34, 2, 2, False)]:
            self.assertEqual(gate(dict(native=dict(tp=27, absent_fp=1),
                                       wasb=dict(tp=tp, fp=fp, absent_fp=alarms))), expected)
