"""Run with python3 tests/test_vio_stage_analysis.py."""
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from vio_stage_analysis import integrate_raw, integrated_velocity, segments


class LocalAnalysis(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(21) * 0.05
        self.gt = np.zeros((21, 17))
        self.gt[:, 0] = np.rint(self.t * 1e9)
        self.gt[:, 1] = self.t
        self.gt[:, 4] = self.gt[:, 8] = 1
        self.tum = np.column_stack((self.t, self.gt[:, 1:4], self.gt[:, [5, 6, 7, 4]]))

    def window(self, tum):
        return next(segments(tum, self.gt, (0.5,)))

    def test_no_scale_fitting_or_gauge_dependence(self):
        yaw = Rotation.from_euler("z", 1.2)
        self.tum[:, 1:4] = yaw.apply(1.02 * self.tum[:, 1:4]) + [7, 3, 5]
        self.tum[:, 4:] = yaw.as_quat()
        result = self.window(self.tum)
        self.assertAlmostEqual(result["rpe_cm"], 1.0)
        self.assertAlmostEqual(result["local_cm"], 1.0)
        self.assertAlmostEqual(result["transport_cm"], 0.0)
        self.assertAlmostEqual(result["chord_bias_cm"], 1.0)

    def test_exact_attitude_transport(self):
        q = Rotation.from_euler("z", self.t)
        self.tum[:, 4:] = q.as_quat()
        self.tum[1:, 1:4] = np.cumsum(q[:-1].apply(np.diff(self.gt[:, 1:4], axis=0)), axis=0)
        result = self.window(self.tum)
        self.assertAlmostEqual(result["local_cm"], 0.0)
        self.assertGreater(result["transport_cm"], 1.0)
        self.assertAlmostEqual(result["transport_cm"], result["rpe_cm"])
        self.assertAlmostEqual(result["yaw_deg"], np.rad2deg(0.5))

    def test_time_pairing_and_gaps(self):
        self.assertEqual(self.window(self.tum[::2])["count"], 6)
        self.assertEqual(list(segments(np.delete(self.tum, [9, 10, 11], axis=0), self.gt, (0.5,))), [])
        with self.assertRaises(ValueError):
            self.window(self.tum[::-1])

    def test_reference_consistency(self):
        self.gt[7, 1] += 0.05
        delta = integrated_velocity(self.gt, self.gt[:, 0])
        self.assertAlmostEqual(np.max(abs(self.gt[:, 1] - delta[:, 0])), 0.05)

    def test_imu_midpoint_and_bias(self):
        raw = np.zeros((21, 7))
        raw[:, 0] = self.gt[:, 0]
        raw[:, 1:] = [0, 0, 0.1, 2.1, 0, 9.81]
        keep, p, q, v = integrate_raw(
            raw,
            raw[[0, 3], 0],
            raw[[2, 4], 0],
            np.tile([0.0, 0.0, 0.1], (2, 1)),
            np.tile([0.1, 0.0, 0.0], (2, 1)),
        )
        self.assertTrue(keep.all())
        np.testing.assert_allclose(p[:, 0], [0.01, 0.0025])
        np.testing.assert_allclose(v[:, 0], [0.2, 0.1])
        np.testing.assert_allclose(q.as_rotvec(), 0.0)
        with self.assertRaises(ValueError):
            integrate_raw(raw, raw[:2, 0] + 5e6, raw[1:3, 0], np.zeros((2, 3)), np.zeros((2, 3)))


class TrackRotationTest(unittest.TestCase):
    def test_signed_tangent(self):
        from vio_stage_analysis import tangent_errors

        # Two tracks at opposite image radii. Tangential slip has a
        # common rotation sign, radial displacement drops out.
        ray = np.array([[1., 0., 1.], [-1., 0., 1.], [0., 0., 1.]])
        residual = np.array([[3., 2.], [5., -2.], [1., 1.]])
        axis = np.tile([0., 0., 1.], (3, 1))
        result = tangent_errors(ray, residual, axis, np.array([200., 100.]))
        np.testing.assert_allclose(result[:2], [2., 2.])
        self.assertTrue(np.isnan(result[2]))

    def test_lag_two_excludes_resets_gaps_and_new_ids(self):
        from vio_stage_analysis import disjoint_pairs

        ids = np.repeat([3, 4, 5, 6], 3)
        frame = np.array([1, 2, 3, 1, 2, 4, 1, 2, 3, 1, 2, 3])
        ok = np.ones(12, dtype=bool)
        ok[6] = False
        segment = np.zeros(12)
        segment[-1] = 1
        np.testing.assert_array_equal(disjoint_pairs(ids, frame, ok, segment), [0])

    def test_common_component_ignores_unsupported_pixels_and_keeps_track_order(self):
        from vio_stage_analysis import subtract_frame_median

        frame = np.array([2, 3, 2, 3, 2, 2])
        slip = np.array([8., -3., 10., 1., 9., 20.])
        valid = np.array([True, True, True, True, True, False])
        errors = subtract_frame_median(frame, slip, valid)
        np.testing.assert_allclose(errors[:5], [-1., -2., 1., 2., 0.])
        self.assertTrue(np.isnan(errors[5]))


if __name__ == "__main__":
    unittest.main()
