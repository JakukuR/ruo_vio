"""Exercise PushStereo through the LAS2 runner with real HF-Direct features."""
import os
from pathlib import Path
import sys
from tempfile import TemporaryFile
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from replay_cabin_cpp import config, generate, run


@unittest.skipUnless(os.environ.get('R680_TEST_HFNET_LOCAL'), 'requires the local HF-Net model')
class RestReplayTest(unittest.TestCase):
    def replay(self, stream):
        args = SimpleNamespace(runner=os.getenv('R680_TEST_RUNNER', ROOT / 'build/vio_las2_runner'),
                               model=os.environ['R680_TEST_HFNET_LOCAL'])
        data, _ = run(args, stream, config(), 'off')
        return data

    def test_stationary_stereo_patch_does_not_launch_with_false_velocity(self):
        with TemporaryFile() as stream:
            generate(stream, 0., 0., 'static', 1051, area=.03)
            data = self.replay(stream)
        # A stationary camera with independent image and IMU noise. Do not
        # accept reduced drift by suppressing poses or reinitializing.
        first = np.flatnonzero(data[:, 3])[0]
        self.assertLessEqual(data[first, 1], 600_000_000)
        self.assertTrue(np.all(data[first:, 3] == 1))
        positions = data[first:, 7:10]
        self.assertLess(np.linalg.norm(positions - positions[0], axis=1).max(), .005)

    def test_slow_departure_and_restart_after_a_stop_on_a_small_patch(self):
        from replay_weak_rest import drive

        with TemporaryFile() as stream:
            drive(stream, .03, travel=.4)
            data = self.replay(stream)
        self.assertTrue(np.all(data[39:, 3] == 1))
        xyz = data[:, 7:10]
        # The 40 cm traversals are separated by a three-second stop.
        for i, j in ((39, 119), (179, 259)):
            self.assertAlmostEqual(np.linalg.norm(xyz[j]-xyz[i]), .4, delta=.02)
        self.assertLess(np.linalg.norm(xyz[119:180]-xyz[119], axis=1).max(), .005)

    def test_quiet_imu_does_not_zero_constant_speed_at_startup(self):
        from replay_weak_rest import drive

        with TemporaryFile() as stream:
            truth = drive(stream, 1., travel=.1, rolling=True)
            data = self.replay(stream)
        first = np.flatnonzero(data[:, 3])[0]
        self.assertLessEqual(data[first, 1], 600_000_000)
        self.assertTrue(np.all(data[first:, 3] == 1))
        # Camera right projects onto negative odometry Y in this level rig.
        delta = data[-1, 7:10] - data[first, 7:10]
        expected = [0., truth[first]-truth[-1], 0.]
        self.assertLess(np.linalg.norm(delta - expected), .015)

    def test_subpixel_coasting_stays_in_motion(self):
        from replay_weak_rest import drive

        with TemporaryFile() as stream:
            truth = drive(stream, 1., travel=.02, rolling=True)
            data = self.replay(stream)
        self.assertTrue(np.all(data[11:, 3] == 1))
        for i in (11, 31):
            delta = data[i+20, 7:10] - data[i, 7:10]
            expected = [0., truth[i]-truth[i+20], 0.]
            self.assertLess(np.linalg.norm(delta - expected), .005)

    def test_image_evidence_can_resolve_motion_at_the_zupt_sigma(self):
        from replay_weak_rest import drive

        with TemporaryFile() as stream:
            truth = drive(stream, 1., travel=.01, rolling=True)
            data = self.replay(stream)
        self.assertTrue(np.all(data[11:, 3] == 1))
        delta = data[-1, 7:10] - data[11, 7:10]
        self.assertLess(np.linalg.norm(delta - [0., truth[11]-truth[-1], 0.]), .005)

    def test_clustered_tracks_do_not_invent_large_forward_velocity(self):
        from replay_weak_rest import drive

        with TemporaryFile() as stream:
            truth = drive(stream, .03, travel=.03, rolling=True)
            data = self.replay(stream)
        self.assertTrue(np.all(data[11:, 3] == 1))
        delta = data[-1, 7:10] - data[11, 7:10]
        self.assertLess(np.linalg.norm(delta - [0., truth[11]-truth[-1], 0.]), .015)

    def test_imu_preroll_does_not_preempt_a_moving_camera_start(self):
        import struct
        from replay_weak_rest import drive

        with TemporaryFile() as stream:
            truth = drive(stream, 1., travel=.1, rolling=True)
            # Give the static initializer a full second of IMU history
            # before presenting any stereo evidence of the motion.
            stream.seek(0)
            imu = bytearray()
            for _ in range(21):
                stamp, n = struct.unpack('<qI', stream.read(12))
                imu.extend(stream.read(56*n))
                pair = stream.read(640*400*2)
            with TemporaryFile() as shifted:
                shifted.write(struct.pack('<qI', stamp, len(imu)//56))
                shifted.write(imu)
                shifted.write(pair)
                shifted.write(stream.read())
                data = self.replay(shifted)
        self.assertTrue(np.all(data[6:, 3] == 1))
        delta = data[-1, 7:10] - data[6, 7:10]
        self.assertLess(np.linalg.norm(delta - [0., truth[26]-truth[-1], 0.]), .015)
    def test_static_background_vetoes_a_textured_moving_panel_at_startup(self):
        from replay_cruise import plane

        with TemporaryFile() as stream:
            plane(stream, .1, 'foreground', 4971, .5)
            data = self.replay(stream)
        self.assertTrue(np.all(data[11:, 3] == 1))
        self.assertLess(np.linalg.norm(data[11:, 7:10]-data[11, 7:10], axis=1).max(), .005)
