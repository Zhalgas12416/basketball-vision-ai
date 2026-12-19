import unittest

import numpy as np

from adapters.player_motion import KalmanBox, appearance, assignment, distance, flow_box


class MotionTests(unittest.TestCase):
    def test_global_assignment_handles_crossing_and_gate(self):
        self.assertEqual(assignment([[.1,.5],[.2,.8]], .5), [(0,1),(1,0)])
        self.assertEqual(assignment([[.3,.12,.08],[.07,.14,1]],.2), [(0,2),(1,0)])

    def test_duplicate_proposals_have_unique_owners(self):
        pairs = assignment(np.ones((4,2)),1.)
        self.assertEqual(len(pairs),2)
        self.assertEqual(len({row for row,col in pairs}),2)
        self.assertEqual(len({col for row,col in pairs}),2)
        self.assertEqual(assignment([[np.nan],[1.]],.5),[])
        self.assertEqual(assignment([], .5),[])

    def test_varying_time_and_prediction_gap(self):
        k = KalmanBox([0,20,40,120],0.)
        for t in [.03,.06,.1,.11,.17,.19,.21,.24]:
            k.predict(t)
            k.update([100*t,20,40+100*t,120])
        near = k.predict(.27)
        uncertainty = k.xx.copy()
        far = k.predict(.42)
        self.assertGreater(far[0]-near[0],10)
        self.assertTrue((k.xx>uncertainty).all())
        self.assertLess(k.mahalanobis([42,20,82,120]), k.mahalanobis([0,20,40,120]))

    def test_crossed_motion_tracks(self):
        tracks = [KalmanBox([x,10,x+30,100],0) for x in (0,100)]
        for t in np.arange(.05,.5,.05):
            for track,x in zip(tracks,[100*t,100-100*t]):
                track.predict(t)
                track.update([x,10,x+30,100])
        for track in tracks:
            track.predict(.65)
        cost = [[track.mahalanobis([x,10,x+30,100]) for x in [35,65]] for track in tracks]
        self.assertEqual(assignment(cost,36), [(0,1),(1,0)])

    def test_rejects_bad_coordinates_or_time(self):
        with self.assertRaises(ValueError):
            KalmanBox([3,4,1,8],1)
        k = KalmanBox([1,2,3,4],1.)
        for t in [0.,1.,np.nan]:
            with self.assertRaises(ValueError):
                k.predict(t)

    def test_bidirectional_tracking_and_textureless_gap(self):
        rng = np.random.default_rng(34)
        image = rng.integers(0,256,(240,240),dtype=np.uint8)
        moved = np.roll(image,(3,-5),axis=(0,1))
        box = [80,40,160,200]
        shifted, quality = flow_box(image,moved,box)
        np.testing.assert_allclose(shifted,[75,43,155,203],atol=.3)
        self.assertGreater(quality,.7)
        self.assertEqual(flow_box(np.zeros_like(image),image,box),(None,0.))

    def test_appearance(self):
        texture = np.random.default_rng(91).integers(0,256,(128,64,3),dtype=np.uint8)
        a = appearance(texture)
        for mode in ["hsv","template","orb"]:
            self.assertAlmostEqual(distance(a,a,mode),0.,places=5)
        b = appearance(np.zeros_like(texture))
        self.assertGreater(distance(a,b),.7)
        self.assertEqual(distance(a,b,"orb"),1.)
