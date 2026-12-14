"""Signed velocity effects at the same exposure with a common reference."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from vio_velocity import velocity_metrics


class VelocityMetricsTest(unittest.TestCase):
    def test_reversal_preserves_scale_sign_but_not_world_bias(self):
        truth = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        err = -0.02 * truth + [0.0, 0.003, 0.004]
        row = velocity_metrics(err, truth)
        self.assertAlmostEqual(row["along_mm_m"], -20.0)
        self.assertAlmostEqual(row["orthogonal_mm_s"], 5.0)
        self.assertAlmostEqual(row["vertical_mm_s"], 4.0)

    def test_large_single_failure_cannot_count_as_many_blocks(self):
        from vio_velocity import block_effect

        t = np.array([0, 1, 2, 3, 5, 10]) * 10 ** 9
        before = np.ones((6, 3))
        after = np.zeros_like(before)
        after[2] = 10
        row = block_effect(t, before, after)
        self.assertEqual(row["blocks"], 3)
        self.assertEqual(row["improved"], 2)
        self.assertGreater(row["delta_mm_s"], 0.0)

    def test_reference_closure_on_irregular_partial_samples(self):
        from vio_velocity import velocity_chord

        # Linear velocity integrates exactly even when neither endpoint
        # coincides with a sample. The baseline position is arbitrary.
        gt = np.zeros((4, 11))
        gt[:, 0] = np.array([0.0, 0.25, 1.0, 2.0]) * 1e9
        gt[:, 8] = [0.0, 0.5, 2.0, 4.0]
        a, b = np.array([1e8, 5e8]), np.array([1.5e9, 1e9])
        values = velocity_chord(gt, a, b)
        np.testing.assert_allclose(values[:, 0], [2.24, 0.75])
        with self.assertRaises(ValueError):
            velocity_chord(gt, -a, b)

    def test_reference_jump_survives_irregular_sampling(self):
        from vio_velocity import reference_check, raw_reference

        gt = np.zeros((4, 11))
        gt[:, 0] = np.array([0.0, 0.25, 1.0, 2.0]) * 1e9
        gt[:, 8] = 1.0
        gt[:, 1] = [0.0, 0.25, 1.02, 2.02]
        check = reference_check(gt, gt[:-1, 0], gt[1:, 0], np.diff(gt[:, 1:4], axis=0))
        audit = raw_reference(gt)
        self.assertEqual(audit["pairs"], 3)
        self.assertAlmostEqual(audit["median_mm"], 0.0)
        self.assertAlmostEqual(audit["delta_ms"], 750.0)
        self.assertEqual(check["raw_start_ns"], 250000000)
        self.assertAlmostEqual(check["raw_peak_mm"], 20.0)
        self.assertAlmostEqual(check["interval_peak_fraction"], 1.0)
