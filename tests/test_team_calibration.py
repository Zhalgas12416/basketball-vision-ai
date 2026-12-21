import unittest

import numpy as np

from identification.team_policy import predict_rows


POLICY = dict(feature="adaptive", method="supported_pair", gate="role", role_threshold=.25)
RETRY = dict(POLICY, retry_calibration=True)
SPEC = ("adaptive", "hsv")


def observations(*visible_by_frame):
    colors = (np.array([-.55, 0, .4]), np.array([.55, 0, .7]))
    result = []
    for frame, teams in enumerate(visible_by_frame):
        for team in teams:
            for person in range(2):
                result.append(dict(clip_id="game", frame_id=frame, timestamp_s=float(frame),
                                   box=(0, 0, 10, 24), temp_track_id=f"{team}-{person}",
                                   calibration=frame == 0, active=True, active_score=1.,
                                   active_reason="synthetic", rgb=(.4 + .3 * team,) * 3,
                                   vectors={SPEC: colors[team]}))
    return result


class TeamCalibrationRetryTest(unittest.TestCase):
    def test_resumes_after_fit_and_preserves_earlier_observations(self):
        rows = observations([0], [0, 1], [0, 1])
        baseline = predict_rows(rows, POLICY, np.ones(len(rows)))
        candidate = predict_rows(rows, RETRY, np.ones(len(rows)))
        self.assertEqual([r["team"] for r in baseline], ["UNKNOWN"] * len(rows))
        for before, after in zip(baseline, candidate, strict=True):
            self.assertEqual(before["box"], after["box"])
            self.assertEqual(before["temp_track_id"], after["temp_track_id"])
            self.assertEqual(before["calibration"], after["calibration"])
            if before["frame_id"] <= 1:
                self.assertEqual(before["team"], after["team"])
                self.assertIsNone(after["prototypes"])
        self.assertEqual([r["team"] for r in candidate if r["frame_id"] == 2], ["A", "A", "B", "B"])

    def test_leaves_single_kit_unassigned(self):
        rows = observations([0], [0], [0], [0])
        actual = predict_rows(rows, RETRY, np.ones(len(rows)))
        self.assertTrue(all(r["team"] == "UNKNOWN" and r["prototypes"] is None for r in actual))

    def test_does_not_change_successful_initialization(self):
        rows = observations([0, 1], [0, 1])
        before = predict_rows(rows, POLICY, np.ones(len(rows)))
        after = predict_rows(rows, RETRY, np.ones(len(rows)))
        fields = ("team", "prototypes", "calibration", "confidence", "version", "p_a")
        self.assertEqual([[r[k] for k in fields] for r in before], [[r[k] for k in fields] for r in after])

    def test_stops_after_four_additional_frames(self):
        rows = observations([0], [0], [0], [0], [0], [0, 1], [0, 1])
        actual = predict_rows(rows, RETRY, np.ones(len(rows)))
        self.assertTrue(all(r["team"] == "UNKNOWN" for r in actual))
