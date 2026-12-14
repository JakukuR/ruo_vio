"""Signed heading increments from the public offline trace analysis."""
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from vio_heading import decompose, windows


class HeadingTest(unittest.TestCase):
    def test_reference_bias_and_gauge(self):
        # Stationary, body Y points up. The gyro reads +0.03 rad/s, and the
        # online bias removes only 0.01 rad/s. The solver cancels half the drift.
        raw = np.zeros((3, 7))
        raw[:, 0] = [0, 5e8, 1e9]
        raw[:, 2] = 0.03
        body = R.from_euler("x", [90], degrees=True)
        gt = np.zeros((3, 17))
        gt[:, 0] = raw[:, 0]
        gt[:, 4:8] = body.as_quat()[:, [3, 0, 1, 2]]
        gt[:, 12] = 0.03
        anchor = R.from_euler("z", [np.pi - 0.005]) * body
        imu = R.from_euler("z", [0.02]) * anchor
        solve = R.from_euler("z", [0.01]) * anchor
        parts = decompose(raw, gt, np.array([0]), np.array([1e9]), np.array([[0., .01, 0.]]),
                          anchor, anchor, imu, imu, solve, solve)
        np.testing.assert_allclose(parts["bias"], 0.02, atol=1e-12)
        np.testing.assert_allclose(parts["solve"], -0.01, atol=1e-12)
        np.testing.assert_allclose(sum(parts.values()), 0.01, atol=1e-12)

    def test_whole_intervals_only_and_no_bridging(self):
        ns = np.arange(10) * 50000000
        valid = np.ones(10, dtype=bool)
        valid[4] = False
        segment = np.zeros(10)
        segment[8:] = 1
        # The first window cuts through the second interval, the second
        # cuts through the first. Do not count a partial gyro increment.
        i, j, sums = windows(ns, valid, segment, np.array([0, 2]), np.array([2, 3]),
                             {"bias": np.array([1., 2.])}, 0.1)
        np.testing.assert_array_equal(i, [0, 1, 5])
        np.testing.assert_array_equal(j, [2, 3, 7])
        np.testing.assert_array_equal(sums["bias"], [1, 2, 0])
