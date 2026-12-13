"""Run with python3 tests/test_euroc_metrics.py from a checkout with NumPy."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from eval_euroc_ate import metric_diagnostics


class MetricDiagnosticsTest(unittest.TestCase):
    def test_direction_error_without_length_error(self):
        t = np.array([0., 10., 30., 40.])
        gt = np.column_stack([t, t * 0., t * 0.])
        est = np.column_stack([t * 0., t, t * 0. + .2])
        result = metric_diagnostics(t, t * 0., est, gt)
        self.assertEqual(result['chord_pairs'], 2)
        self.assertEqual(result['horizontal_drift_pairs'], 2)
        self.assertAlmostEqual(result['chord_rmse_m'], 0.)
        self.assertAlmostEqual(result['horizontal_drift_rmse_m'], 30. * np.sqrt(2.))
        self.assertAlmostEqual(result['vertical_rmse_m'], .2)
        self.assertAlmostEqual(result['horizontal_rmse_m'], np.sqrt(2. * np.mean(t ** 2)))

    def test_gaps_and_timestamp_quality(self):
        t = np.array([0., 9.9, 10., 29.9, 30.])
        xyz = np.column_stack([t, t * 0., t * 0.])
        offsets = np.array([0., 0., 0., 0., .004])
        result = metric_diagnostics(t, offsets, xyz * 1.1, xyz)
        self.assertEqual(result['chord_pairs'], 1)
        self.assertAlmostEqual(result['chord_rmse_m'], 1.)
        self.assertEqual(result['horizontal_drift_pairs'], 0)
        self.assertNotIn('horizontal_drift_rmse_m', result)
        with self.assertRaises(ValueError):
            metric_diagnostics(t[::-1], offsets, xyz, xyz)


if __name__ == '__main__':
    unittest.main()
