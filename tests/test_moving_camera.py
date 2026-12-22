import unittest

import cv2
import numpy as np

from geometry.moving_camera import fit_registration, geometry, rim_segments


class MovingCameraTests(unittest.TestCase):
    def test_registration_recovers_translation_and_rejects_missing_features(self):
        points = [(float(x), float(y)) for x in range(50, 581, 45) for y in range(28, 191, 27)]
        descriptors = np.random.default_rng(11).integers(0, 256, (len(points), 32), dtype=np.uint8)
        source = ([cv2.KeyPoint(x, y, 3) for x, y in points], descriptors)
        shifted = ([cv2.KeyPoint(x + 18, y + 6, 3) for x, y in points], descriptors)
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        matrix, support, error = fit_registration(source, shifted, matcher)
        np.testing.assert_allclose(matrix, [[1, 0, 18], [0, 1, 6], [0, 0, 1]], atol=1e-6)
        self.assertGreater(support, 10)
        self.assertLess(error, 1e-5)
        self.assertIsNone(fit_registration(source, ([], None), matcher))

    def test_maps_court_and_rim_separately_and_suppresses_offscreen_rim(self):
        translate = np.array([[1., 0, 30], [0, 1., 20], [0, 0, 1.]])
        model = dict(image_to_court=np.eye(3).tolist())
        floor, box = geometry(model, (50, 40, 90, 55), translate, (300, 200))
        np.testing.assert_allclose(np.reshape(floor, (3, 3)) @ [80,60,1], [50,40,1])
        self.assertEqual(box, [80,60,120,75])
        self.assertIsNone(geometry(model, (270,30,295,50), translate, (300,200))[1])

    def test_stabilized_rim_evidence_breaks_at_gaps_and_preserves_native_pixels(self):
        inverse = [1,0,-30,0,1,-20,0,0,1]
        rim = [50,40,90,55]
        evidence = [dict(frame_id=i, ball_u=85, ball_v=65) for i in range(4)]
        camera = [dict(anchor_id=a, rim=rim if a else None, image_to_anchor=inverse)
                  for a in ("left", None, "left", "right")]
        spans = list(rim_segments(evidence, camera, {"left": rim, "right": rim}))
        self.assertEqual([[f["frame_id"] for f in frames] for frames, _ in spans], [[0],[2],[3]])
        frame = spans[0][0][0]
        self.assertEqual((frame["ball_u"],frame["ball_v"]), (55,45))
        self.assertEqual(frame["native_ball"], (85,65))

    def test_sparse_review_keeps_one_unobserved_frame_between_equal_anchors(self):
        inverse = [1,0,0,0,1,0,0,0,1]
        rim = [50,40,90,55]
        evidence = [dict(frame_id=i,timestamp_s=i/30,state="UNASSIGNED",ball_u=85,ball_v=65)
                    for i in range(3)]
        evidence[1].update(state="MISSING",ball_u=None,ball_v=None)
        good = dict(anchor_id="left",rim=rim,image_to_anchor=inverse)
        missing = dict(anchor_id=None,rim=None,image_to_anchor=None)
        rows = [good,missing,good]
        segment, = rim_segments(evidence, rows, {"left": rim}, bridge_missing_frame=True)
        self.assertEqual([r["frame_id"] for r in segment[0]], [0,1,2])
        self.assertIsNone(segment[0][1]["ball_u"])
        rows[2] = dict(good,anchor_id="right")
        self.assertEqual(len(list(rim_segments(evidence,rows,{"left":rim,"right":rim},
                                               bridge_missing_frame=True))), 2)
