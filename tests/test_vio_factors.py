"""Synthetic checks for fixed-input factor probes and endpoint conventions."""
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from vio_factor_analysis import Replay, trial_tables, velocity_terms


class FactorTests(unittest.TestCase):
    def test_revised_anchor_is_not_an_inertial_rotation_error(self):
        # Both endpoints were rotated by the same tilt during this solve.
        # The pre-solve and published anchors used the identity.
        r = Replay.__new__(Replay)
        r.index = {(0, 1): 1}
        r.anchor = np.array([0, 0])
        r.hist = np.array([-1, 0])
        r.state = np.zeros((2, 9))
        r.q = Rotation.identity(2)
        r.p = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        r.f = dict(edge=np.zeros(2), reset=np.zeros(2))
        r.h = {}
        tilt = Rotation.from_rotvec([0.0, 0.01, 0.0])

        def put(tab, prefix, p, q):
            for label, values in [("xyz", p), (["qx", "qy", "qz", "qw"], q.as_quat())]:
                for key, value in zip(label, values.T):
                    tab[prefix + key] = value

        put(r.h, "a", np.zeros((1, 3)), Rotation.from_quat([tilt.as_quat()]))
        for prefix in ["anchor_", "imu_", "ba_", "v_"]:
            put(r.f, prefix, r.p.copy() if prefix == "imu_" else np.zeros((2, 3)), r.q)
        for prefix in ["solve_", "out_"]:
            put(r.f, prefix, tilt.apply(r.p), Rotation.from_quat([r.q[0].as_quat(), tilt.as_quat()]))
        a = r.compare([(0, 1)], "test")
        self.assertAlmostEqual(a["relative_mrad"], 0.0)
        self.assertAlmostEqual(a["relative_mm"], 0.0)
        self.assertAlmostEqual(a["published_mrad"], 10.0)
        self.assertAlmostEqual(a["anchor_revision_mrad"], 10.0)
        self.assertAlmostEqual(a["imu_mrad"], 0.0)

    def test_velocity_changes_preserve_common_correction(self):
        e0 = np.array([[1.0, 0.5, 0.0]])
        prediction = e0 + [2.0, 0.0, 0.0]
        correction = np.array([[-0.8, 0.3, 0.2]])
        old = np.array([[3.0, 2.0, 1.0]])
        imu, revised, increment = velocity_terms(
            e0, prediction, old, old + correction, prediction + correction
        )
        np.testing.assert_allclose(imu, [[2.0, 0.0, 0.0]])
        np.testing.assert_allclose(revised, correction)
        np.testing.assert_allclose(increment, 0.0, atol=1e-14)

    def test_trial_grouping_keeps_same_timestamp(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "probe.csv"
            p.write_text("ns,trial,accepted\n150,control,3\n150,no_pixels,0\n")
            records = dict(trial_tables(p))
            self.assertEqual(len(records), 2)
            self.assertEqual(records["no_pixels"]["accepted"][0], 0)
            self.assertEqual(records["control"]["ns"][0], records["no_pixels"]["ns"][0])


if __name__ == "__main__":
    unittest.main()
