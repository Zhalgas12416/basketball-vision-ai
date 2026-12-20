import json
import unittest

from identification.team_metrics import evaluate


def row(truth, prediction, t=0., p=None, clip="c", subject=None):
    return dict(clip_id=clip, timestamp_s=t, frame_id=round(60*t), temp_track_id="d",
                subject=subject, truth=truth, team=prediction, p_a=p)


class TeamMetricsTest(unittest.TestCase):
    def test_abstention_nonplayer_and_missing(self):
        scores = evaluate([row("A", "A"), row("A", "UNKNOWN"), row("B", "A"),
                           row("B", "NONPLAYER"), row("NONPLAYER", "A"), row(None, "B")])
        self.assertEqual(scores["accuracy"], .25)
        self.assertEqual(scores["coverage"], .5)
        self.assertEqual(scores["precision"], .5)
        self.assertEqual(scores["macro_f1"], .25)
        self.assertEqual(scores["other_assigned"], 1)
        self.assertEqual(scores["track"]["mixed_truth_excluded"], 1)
        self.assertEqual(scores["confusion"]["B"]["NONPLAYER"], 1)

    def test_permutation_and_merged_clusters(self):
        swapped = evaluate([row("A", "B"), row("B", "A")]*2)
        self.assertEqual(swapped["accuracy"], 0)
        self.assertEqual(swapped["ari"], 1)
        self.assertAlmostEqual(swapped["nmi"], 1)
        merged = evaluate([row("A", "A"), row("B", "A")])
        self.assertEqual(merged["ari"], 0)
        self.assertEqual(merged["nmi"], 0)
        independent = evaluate([row(t, p) for t in "AB" for p in "AB"])
        self.assertAlmostEqual(independent["ari"], -.5)
        self.assertEqual(independent["nmi"], 0)

    def test_reliability_includes_abstentions(self):
        scores = evaluate([row("A", "UNKNOWN", p=.5), row("B", "A", p=1.), row("B", "B")])
        self.assertEqual(scores["brier"], .625)
        self.assertEqual(scores["ece"], .75)
        self.assertEqual(scores["probability_rows"], 2)
        with self.assertRaises(ValueError):
            evaluate([row("A", "A", p=float("nan"))])

    def test_clip_isolation_recovery_and_tied_plurality(self):
        scores = evaluate([row("A", "A", .2), row("A", "B", 0), row("B", "B", .3, clip="d")])
        self.assertEqual(scores["switches"], 1)
        self.assertEqual(scores["track"]["accuracy"], .5)
        self.assertEqual(scores["track"]["coverage"], .5)
        self.assertAlmostEqual(scores["track"]["first_correct_s"], .1)
        self.assertAlmostEqual(scores["track"]["recovery_s"], .2)
        self.assertEqual(scores["per_clip"]["d"]["accuracy"], 1)
        self.assertEqual(evaluate([row("A","A"), row("A","B",5.)])["switches"], 0)

    def test_subjects_and_json(self):
        scores = evaluate([row("A", "A", subject=str(i)) for i in range(8)])
        self.assertEqual(scores["subject_bootstrap"]["ci95"], [1., 1.])
        self.assertEqual(scores["physical"]["labelled"], 8)
        self.assertIsNone(evaluate([])["subject_bootstrap"])
        json.dumps(scores, allow_nan=False)
        json.dumps(evaluate([]), allow_nan=False)
