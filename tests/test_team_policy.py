import unittest
from unittest.mock import patch
import numpy as np
from identification.team_policy import abstain_team_assignments, apply_policy, predict_rows
from identification.team_stress import scene


class TeamPolicyTest(unittest.TestCase):
    def setUp(self):
        self.rows=list(scene("clean"))
        self.policy=dict(feature="adaptive",method="gmm",gate="role",role_threshold=.25)

    def test_rejected_row_preserves_track(self):
        scores=np.ones(len(self.rows))
        scores[-1]=.0
        out=predict_rows(self.rows,self.policy,scores)
        self.assertEqual([r["temp_track_id"] for r in out],[r["temp_track_id"] for r in self.rows])
        self.assertEqual([r["box"] for r in out],[r["box"] for r in self.rows])
        self.assertEqual(out[-1]["team"],"NONPLAYER")
        self.assertTrue(self.rows[-1]["active"])

    def test_no_reference_dependency(self):
        scores=np.ones(len(self.rows))
        a=predict_rows(self.rows,self.policy,scores)
        b=predict_rows([dict(r,truth=None,subject=None) for r in self.rows],self.policy,scores)
        self.assertEqual([r["team"] for r in a],[r["team"] for r in b])

    def test_bad_role_scores(self):
        for x in (None, [1], np.full(len(self.rows),np.nan)):
            with self.assertRaises(ValueError):
                predict_rows(self.rows,self.policy,x)

    def test_assignment_gate_preserves_tracks_and_team_evidence(self):
        predictions = predict_rows(self.rows, self.policy, np.ones(len(self.rows)))
        assigned = [i for i, row in enumerate(predictions) if row["team"] in ("A", "B")]
        self.assertGreaterEqual(len(assigned), 2)
        veto, edge = assigned[:2]
        scores = np.ones(len(self.rows))
        scores[veto] = .25
        scores[edge] = .26
        screened = abstain_team_assignments(self.rows, predictions, scores, .26)
        self.assertEqual(screened[veto]["team"], "AMBIGUOUS")
        self.assertEqual(screened[veto]["reason"], "assignment_role_abstention")
        self.assertIsNone(screened[veto]["p_a"])
        self.assertTrue(screened[veto]["active"])
        self.assertEqual(screened[edge]["team"], predictions[edge]["team"])
        for actual, original in zip(screened, predictions, strict=True):
            for field in ("temp_track_id", "box", "active", "prototypes", "evidence"):
                self.assertEqual(actual[field], original[field])

    def test_referee_guard_only_withholds_existing_assignments(self):
        scores = np.ones(len(self.rows))
        preview = predict_rows(self.rows, self.policy, scores)
        assigned = [i for i, row in enumerate(preview) if row["team"] in ("A", "B")]
        incumbent_veto, guard_veto, retain = assigned[:3]
        incumbent_scores = scores.copy()
        incumbent_scores[incumbent_veto] = .1
        guard_scores = scores.copy()
        guard_scores[guard_veto] = .1
        runner_gate = {"model": {}, "threshold": .26}
        with patch("identification.team_policy.features_for_rows"), patch(
            "identification.team_policy.score_role", side_effect=[scores, incumbent_scores, guard_scores],
        ):
            output = apply_policy(self.rows, {}, self.policy, {},
                                  assignment_role_gate=runner_gate, referee_guard=runner_gate)

        self.assertEqual(output[incumbent_veto]["reason"], "assignment_role_abstention")
        self.assertEqual(output[guard_veto]["reason"], "referee_guard_abstention")
        self.assertEqual(output[guard_veto]["assignment_role_score"], 1.)
        self.assertEqual(output[retain]["team"], preview[retain]["team"])
        for actual, original in zip(output, preview, strict=True):
            for field in ("temp_track_id", "box", "active", "prototypes", "evidence"):
                self.assertEqual(actual[field], original[field])
