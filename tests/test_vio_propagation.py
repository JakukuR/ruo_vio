"""Public, offline propagation diagnostics in SI units."""
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from vio_propagation import decompose


class PropagationTest(unittest.TestCase):
    def test_stationary_tilt_and_bias_cancel(self):
        # A stationary body. A tilted orientation and a wrong accelerometer
        # bias produce identical held specific force, in spite of both errors.
        up = np.array([[0.0, 0.0, 9.81]])
        tilt = Rotation.from_euler("x", [30.0], degrees=True)
        ba = up - tilt.inv().apply(up)
        ns = np.array([0.0, 1e8, 2e8])
        raw = np.column_stack([ns, np.zeros((3, 3)), np.tile(up, (3, 1))])
        gt = np.zeros((3, 17))
        gt[:, 0] = ns
        gt[:, 4] = 1.0
        z = np.zeros((1, 3))
        v = np.array([[0.2, 0.0, 0.0]])
        parts = decompose(raw, gt, ns[:1], ns[-1:], tilt, v, z, ba)
        np.testing.assert_allclose(parts["gravity"], [[0.0, -0.981, 0.262858]], atol=1e-6)
        np.testing.assert_allclose(parts["accel_bias"], -parts["gravity"], atol=1e-12)
        np.testing.assert_allclose(parts["total"], v, atol=1e-12)

    def test_reference_orientation_separates_turn_error_from_force_error(self):
        # Gyro reports 90 deg/s, but the reference stays still. A constant
        # horizontal force error integrates to 1 m/s under reference rotation.
        ns = np.array([0.0, 1e9])
        raw = np.column_stack([ns, np.tile([0.0, 0.0, np.pi / 2, 1.0, 0.0, 9.81], (2, 1))])
        gt = np.zeros((2, 17))
        gt[:, 0] = ns
        gt[:, 4] = 1.0
        z = np.zeros((1, 3))
        parts = decompose(
            raw,
            gt,
            ns[:1],
            ns[1:],
            Rotation.identity(1),
            z,
            z,
            z,
            predicted=np.array([[0.5, 0.6, 0.0]]),
        )
        np.testing.assert_allclose(parts["force_residual"], [[1.0, 0.0, 0.0]], atol=1e-12)
        np.testing.assert_allclose(parts["turn_residual"], [[-0.5, 0.5, 0.0]], atol=1e-12)
        np.testing.assert_allclose(parts["online_minus_raw"], [[0.0, 0.1, 0.0]], atol=1e-12)

    def test_bias_substitutions_do_not_include_online_filter_or_half_interaction(self):
        from vio_propagation import summarize

        # Both gyro and accelerometer offsets are reported in reference data.
        # Removing only the latter leaves a 90 degree rotation with zero force.
        ns = np.array([0.0, 1e9])
        raw = np.column_stack([ns, np.tile([0.0, 0.0, np.pi / 2, 1.0, 0.0, 0.0], (2, 1))])
        gt = np.zeros((2, 17))
        gt[:, 0] = ns
        gt[:, 4] = 1.0
        gt[1, 10] = -9.81
        gt[:, 13] = np.pi / 2
        gt[:, 14] = 1.0
        z = np.zeros((1, 3))
        parts = decompose(
            raw,
            gt,
            ns[:1],
            ns[1:],
            Rotation.identity(1),
            z,
            z,
            z,
            predicted=np.array([[5.0, 0.0, -9.81]]),
        )
        row = summarize(parts)
        self.assertAlmostEqual(row["ref_ba"], 0.0)
        self.assertAlmostEqual(row["ref_bg"], 1000.0)
        self.assertAlmostEqual(row["delta"], 5000.0)

    def test_off_grid_camera_exposures_are_compared_in_same_body_frame(self):
        from vio_propagation import prediction_errors

        gt = np.zeros((2, 17))
        gt[:, 0] = [0, 100000000]
        gt[:, 4] = 1.0
        gt[1, 8] = 1.0
        # The estimator's world is rotated by 90 degrees, with a large
        # constant velocity error. Both velocity increments still agree.
        f = {"anchor_ns": gt[:1, 0], "ns": gt[1:, 0]}
        for k in ["anchor_", "imu_"]:
            for name, v in zip(
                ["qx", "qy", "qz", "qw"], Rotation.from_euler("z", 90.0, degrees=True).as_quat()
            ):
                f[k + name] = np.array([v])
        for name, v, a in zip("xyz", [5.0, 1.0, 0.0], [5.0, 0.0, 0.0]):
            f["av_" + name] = np.array([a])
            f["pred_v_" + name] = np.array([v])
        out = prediction_errors(f, gt, np.array([0]))
        self.assertAlmostEqual(out["delta_mm_s"], 0.0)
        self.assertAlmostEqual(out["end_mm_s"], 5000.0)

    def test_half_step_resampling_preserves_integer_nanoseconds(self):
        from replay_vio_stages import resample_imu
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as root:
            src, dst = Path(root) / "source", Path(root) / "resampled"
            src.write_text(
                "#time,gyro,accel\n1400000000000000123,0,1,2,3,4,5\n"
                "1400000000005000123,2,3,4,5,6,7\n"
            )
            resample_imu(src, dst)
            self.assertEqual(
                dst.read_text().splitlines()[1], "1400000000002500123,1.0,2.0,3.0,4.0,5.0,6.0"
            )

    def test_reconstructs_revised_velocity_in_previous_body_frame(self):
        from vio_propagation import revised_anchor

        # Previous orientation is +90 deg yaw. A change along previous body
        # X therefore adds one unit of world Y, independent of the final yaw.
        current = Rotation.from_euler("z", [150.0], degrees=True)
        relative = Rotation.from_euler("z", [60.0], degrees=True)
        rotation, velocity = revised_anchor(
            current, np.array([[4.0, 3.0, 1.0]]), relative, np.array([[1.0, 0.0, 0.0]])
        )
        np.testing.assert_allclose(velocity, [[4.0, 2.0, 1.0]], atol=1e-14)
        np.testing.assert_allclose(rotation.apply([1.0, 0.0, 0.0]), [[0.0, 1.0, 0.0]], atol=1e-14)
