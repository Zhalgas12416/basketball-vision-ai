import json
import unittest

import numpy as np

from scripts.trajectory_evaluation import evaluate, synthetic


class TrajectoryEvaluationTests(unittest.TestCase):
    def test_sparse_labels_and_uncovered_positions(self):
        t = np.arange(5) / 30
        truth = np.zeros((5, 2))
        truth[3] = np.nan
        xy = np.array([[3, 4], [16, 0], [0, 18], [300, 100], [np.nan, np.nan]])
        row, = evaluate(t, xy, truth, ['raw'], {})
        self.assertEqual(row['n'], 4)
        self.assertEqual(row['hits'], 2)
        self.assertEqual(row['misplaced'], 1)
        self.assertEqual(row['coverage'], .75)
        self.assertEqual(row['median_px'], 16)
        self.assertAlmostEqual(row['rmse_px'], np.sqrt((25 + 256 + 324) / 3))
        self.assertEqual(row['natural_n'], 1)
        self.assertIsNone(row['natural_median_px'])
        self.assertIsNone(row['delta_low_px'])
        self.assertIsNone(row['ellipse95_coverage'])

    def test_holdouts_are_paired_and_disjoint_from_natural_gaps(self):
        t = np.arange(45) / 30
        truth = np.column_stack([t * 30, t * 60])
        xy = truth.copy()
        xy[20] = np.nan
        before = xy.copy()
        raw, linear = evaluate(t, xy, truth, ['raw', 'linear'], {})
        np.testing.assert_equal(before, xy)
        for prefix in ('natural', 'gap1', 'gap3', 'gap6'):
            self.assertGreater(raw[prefix + '_n'], 0)
            self.assertEqual(raw[prefix + '_n'], linear[prefix + '_n'])
            self.assertEqual(raw[prefix + '_coverage'], 0)
            self.assertEqual(linear[prefix + '_coverage'], 1)
            self.assertAlmostEqual(linear[prefix + '_mean_px'], 0)

    def test_holdouts_require_continuous_labelled_samples(self):
        t = np.array([0, 1, 9, 10, 11, 12]) / 30
        xy = np.zeros((6, 2))
        truth = xy.copy()
        truth[4] = np.nan
        row, = evaluate(t, xy, truth, ['linear'], {})
        self.assertEqual(row['gap1_n'], 0)
        self.assertIsNone(row['gap1_coverage'])

    def test_no_labels_does_not_imply_perfect_detection(self):
        row, = evaluate([0], [[1, 1]], [[np.nan, np.nan]], ['raw'], {})
        self.assertIsNone(row['coverage'])
        self.assertIsNone(row['mean_px'])
        json.dumps(row, allow_nan=False)

    def test_synthetic_impacts_and_known_outliers(self):
        methods = ['raw', 'linear', 'savgol', 'cv', 'ca', 'rts', 'hybrid']
        rows = synthetic(methods, {})
        json.dumps(rows, allow_nan=False)
        self.assertEqual([r['method'] for r in rows], methods)
        self.assertEqual(rows[0]['delta_high_px'], 0)
        for row in rows:
            self.assertEqual(row['abrupt_n'], 5)
            self.assertEqual(row['raw_outliers'], 5)
            self.assertEqual(row['natural_n'], 10)
            self.assertEqual(row['hits'] + row['misplaced'], row['covered'])
            self.assertLessEqual(row['min_ms'], row['elapsed_ms'])
            self.assertGreaterEqual(row['max_ms'], row['elapsed_ms'])
        self.assertGreater(rows[-1]['cov_n'], 0)
        self.assertGreater(rows[-1]['rejected_outliers'], 0)
        self.assertLessEqual(rows[-1]['ellipse95_coverage'], 1)
