"""Single-ride packet replays with analytic height and independent visual controls."""
import io
import struct
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cabin_motion import estimate_ride


def ride(acceleration=.8, *, brake=True, lateral=False, drift=0., gap=False, scene="fixed"):
    rng = np.random.default_rng(132)
    image = rng.integers(0, 256, (80, 96), dtype=np.uint8)
    stream = io.BytesIO()
    # The fixed camera need not be level. A constant sensor offset is present.
    up = np.array([0., -.8, .6])
    for i in range(180):
        stream.write(struct.pack("<qI", (i + 1) * 50_000_000, 10))
        for k in range(10):
            t = (10 * i + k + 1) * 5_000_000
            a = acceleration * (int(2e9 <= t < 3e9) - int(brake and 6e9 <= t < 7e9))
            force = up * (9.80665 + drift * t * 1e-9)
            force += a * (np.array([1., 0., 0.]) if lateral else up)
            force += [.03, -.08, .04] + rng.normal(0, .01, 3)
            if gap and t >= 3e9:
                t += 200_000_000
            stream.write(struct.pack("<q6d", t, 0., 0., 0., *force))
        if scene == "outside" and 40 < i < 160:
            image = np.roll(image, 1, axis=0)
        if scene == "dark":
            image.fill(1)
        stream.write(image.tobytes())
        stream.write(np.roll(image, -4, axis=1).tobytes())
    stream.seek(0)
    return stream


class CabinMotionTest(unittest.TestCase):
    def test_fixed_camera_observes_signed_floor_change(self):
        for acceleration, expected in ((.8, 3.2), (-.8, -3.2)):
            with self.subTest(acceleration=acceleration):
                result = estimate_ride(ride(acceleration), width=96, height=80)
                self.assertTrue(result["accepted"], result)
                self.assertAlmostEqual(result["height_m"], expected, delta=.04)

    def test_rejects_stationary_bias_horizontal_motion_unfinished_ride_and_gap(self):
        for case in (dict(acceleration=0.), dict(acceleration=0., drift=.04),
                     dict(lateral=True), dict(brake=False), dict(gap=True)):
            with self.subTest(case=case):
                result = estimate_ride(ride(**case), width=96, height=80)
                self.assertFalse(result["accepted"], result)
                self.assertIsNone(result["height_m"])

    def test_rejects_world_relative_motion_and_dark_cabin(self):
        for scene in ("outside", "dark"):
            with self.subTest(scene=scene):
                result = estimate_ride(ride(scene=scene), width=96, height=80)
                self.assertFalse(result["accepted"], result)
                self.assertIsNone(result["height_m"])

    def test_camera_must_cover_the_same_interval_as_imu(self):
        stream = ride()
        packet_size = 12 + 10 * 56 + 2 * 80 * 96
        for i in range(180):
            stream.seek(i * packet_size)
            stream.write(struct.pack("<q", (i + 1) * 50_000_000 + 2_000_000_000))
        stream.seek(0)
        self.assertFalse(estimate_ride(stream, 96, 80)["accepted"])

    def test_only_accepted_rides_produce_cabin_relative_imu(self):
        raw = ride()
        relative = io.BytesIO()
        estimate_ride(raw, 96, 80, relative_stream=relative)
        self.assertEqual(len(relative.getvalue()), len(raw.getvalue()))
        # At 2.5 s the true cabin pulse is +0.8 m/s², independent of camera tilt.
        offset = 49 * (12 + 560 + 2 * 80 * 96) + 12
        before = struct.unpack_from("<q6d", raw.getvalue(), offset)
        after = struct.unpack_from("<q6d", relative.getvalue(), offset)
        self.assertEqual(before[:4], after[:4])
        np.testing.assert_allclose(np.subtract(before[4:], after[4:]), [0., -.64, .48], atol=.025)
        rejected = io.BytesIO()
        estimate_ride(ride(scene="outside"), 96, 80, relative_stream=rejected)
        self.assertEqual(rejected.getvalue(), b"")


class ShadowReplayTest(unittest.TestCase):
    @staticmethod
    def replay(stream, **kwargs):
        from cabin_shadow import replay
        right = np.eye(4)
        right[0, 3] = .08
        camera = dict(width=96, height=80, fx=80., fy=80., cx=48., cy=40., distortion=[0.]*4)
        rig = dict(left=camera, right=camera, t_b_c0=np.eye(4).ravel(),
                   t_b_c1=right.ravel(), cam_imu_time_offset_s=0.)
        return replay(stream, rig, **kwargs)

    def test_entry_with_no_door_or_future_braking_frames(self):
        # Cut the packet stream off 0.8 s after launch.
        prefix = ride().read(56 * (12 + 560 + 2 * 80 * 96))
        events = self.replay(io.BytesIO(prefix))
        self.assertEqual([e['event'] for e in events], ['enter'])
        self.assertGreater(events[0]['time_s'], 2.)

    def test_end_of_ride_signed_height_and_buffered_compensation(self):
        for sign in (-1, 1):
            stream = ride(sign*.8)
            output = io.BytesIO()
            events = self.replay(stream, relative_stream=output)
            self.assertEqual([e['event'] for e in events], ['enter', 'stop'])
            self.assertAlmostEqual(events[-1]['height_m'], sign*3.2, delta=.06)
            self.assertTrue(7.8 < events[-1]['time_s'] < 9.)
            self.assertEqual(len(output.getvalue()), len(stream.getvalue()))
            # A packet before confirmation, but within the launch pulse.
            offset = 42 * (12 + 560 + 2 * 80 * 96) + 12
            before, after = (struct.unpack_from('<q6d', s.getvalue(), offset)
                             for s in (stream, output))
            self.assertEqual(before[:4], after[:4])
            np.testing.assert_allclose(np.subtract(before[4:], after[4:]),
                                       sign*np.array([0., -.64, .48]), atol=.03)

    def test_visual_loss_after_confirmation_has_a_deadline(self):
        n = 12 + 560 + 2 * 80 * 96
        for frames, expected in [(5, ['enter', 'hold', 'resume', 'stop']),
                                 (30, ['enter', 'hold', 'abort'])]:
            raw = ride()
            for i in range(70, 70 + frames):
                raw.seek(i*n + 12 + 560)
                raw.write(bytes(2*80*96))
            raw.seek(0)
            events = self.replay(raw)
            self.assertEqual([e['event'] for e in events], expected)

    def test_non_rides_are_bit_identical_and_gap_cancels_active_ride(self):
        for case in [dict(scene='outside'), dict(scene='dark'), dict(lateral=True),
                     dict(acceleration=0.), dict(acceleration=0., drift=.04)]:
            raw, out = ride(**case), io.BytesIO()
            self.assertEqual(self.replay(raw, relative_stream=out), [], case)
            self.assertEqual(out.getvalue(), raw.getvalue())
        events = self.replay(ride(gap=True))
        self.assertEqual([e['event'] for e in events], ['enter', 'abort'])

    def test_gentle_braking_onset_preserves_confirmed_coast(self):
        raw = ride()
        # 50 ms between quiet (<0.10) and definite braking (>0.15).
        for k in range(10):
            raw.seek(120*(12 + 560 + 2*80*96) + 12 + 56*k + 32)
            raw.write(struct.pack('<3d', 0., -.8*(9.80665-.125)-.08, .6*(9.80665-.125)+.04))
        raw.seek(0)
        self.assertEqual(self.replay(raw)[-1]['event'], 'stop')

    def test_drifting_accel_offset_at_stop(self):
        events = self.replay(ride(drift=.008))
        self.assertEqual(events[-1]['event'], 'stop')
        self.assertAlmostEqual(events[-1]['height_m'], 3.2, delta=.06)

    def test_local_texture_on_plain_wall(self):
        raw = ride()
        image = np.full((80, 96), 128, np.uint8)
        image[20:60, 24:72] = np.random.default_rng(57).integers(109, 147, (40, 48))
        for frame in range(180):
            raw.seek(frame*(12 + 560 + 2*80*96) + 12 + 560)
            raw.write(image.tobytes() + np.roll(image, -4, axis=1).tobytes())
        raw.seek(0)
        self.assertEqual([e['event'] for e in self.replay(raw)], ['enter', 'stop'])

    def test_offset_can_change_more_than_the_quiet_threshold(self):
        events = self.replay(ride(drift=.02))
        self.assertEqual(events[-1]['event'], 'stop')
        self.assertAlmostEqual(events[-1]['height_m'], 3.2, delta=.08)

    def test_blind_launch_cannot_be_reinterpreted_as_a_launch_at_braking(self):
        for first in (0, 38):
            raw = ride()
            for frame in range(first, 65):
                raw.seek(frame*(12 + 560 + 2*80*96) + 12 + 560)
                raw.write(bytes(2*80*96))
            raw.seek(0)
            self.assertFalse(self.replay(raw))
