import unittest
from unittest.mock import patch

import numpy as np

from adapters.multiscale import MODES, detect, proposals


class MultiscaleTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((540, 960, 3), np.uint8)
        self.empty = np.empty((0, 5))

    @patch("adapters.multiscale.infer")
    def test_shared_views_and_empty_detections(self, infer):
        infer.return_value = self.empty
        self.assertEqual(proposals(None, self.frame), {k: [] for k in MODES})
        self.assertEqual(infer.call_count, 6)
        views = [call.args[2] for call in infer.call_args_list]
        self.assertEqual(views[0], (0, 0, 960, 540))
        self.assertEqual(views[3:], [(0, 54, 432, 486), (264, 54, 696, 486),
                                     (528, 54, 960, 486)])

    @patch("adapters.multiscale.infer")
    def test_full_frame_only_preserves_weak_and_native_edges(self, infer):
        infer.return_value = np.array([[0, 0, 80, 170, .20], [520, 4, 650, 155, .19]])
        self.assertEqual(detect(None, self.frame, mode="full"), [[0, 0, 80, 170, .20]])
        infer.assert_called_once()

    @patch("adapters.multiscale.infer")
    def test_tiles_confirm_weak_boxes_and_reject_seam_fragments(self, infer):
        infer.side_effect = [
            np.array([[300, 100, 365, 320, .26]]),
            np.array([[299, 101, 367, 321, .75], [394, 110, 432, 318, .93],
                      [0, 114, 55, 315, .89]]),
            np.array([[302, 99, 366, 319, .85], [475, 87, 531, 325, .60]]),
            self.empty,
        ]
        result = proposals(None, self.frame, modes=("tiles", "supported"))
        self.assertEqual(len(result["tiles"]), 3)
        self.assertEqual(result["supported"], [[0, 114, 55, 315, .89],
                                               [302, 99, 366, 319, .85]])

    def test_bad_inputs_fail_before_inference(self):
        with self.assertRaises(ValueError):
            detect(None, self.frame, mode="invalid")
        with self.assertRaises(ValueError):
            detect(None, self.frame[:, :, 0])
