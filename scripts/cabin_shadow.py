"""Experimental door-blind detector for a stationary stereo rig. No VIO state writes."""
from collections import deque
import struct

import cv2
import numpy as np

from cabin_motion import _packets


def _view(pair):
    # A small textured patch can be diluted by a large featureless wall.
    # Require two informative cells in each eye, then compare the whole view.
    _, h, w = pair.shape
    h, w = min(100, h//4*4), min(160, w//4*4)
    if not h or not w:
        return None
    x = np.array([cv2.resize(eye, (w, h), interpolation=cv2.INTER_AREA)
                  for eye in pair], dtype=np.float32)
    x -= x.mean(axis=(1, 2), keepdims=True)
    scale = x.std(axis=(1, 2), keepdims=True)
    if scale.min() < 6.:
        cells = x.reshape(2, 4, h//4, 4, w//4).std(axis=(2, 4))
        if np.min((cells >= 6.).sum(axis=(1, 2))) < 2:
            return None
    return (x / scale).reshape(2, -1)


def _camera(c):
    k = np.array([[c['fx'], 0., c['cx']], [0., c['fy'], c['cy']], [0., 0., 1.]])
    d = np.asarray(c['distortion'], dtype=float)
    if c.get('model') == 'kannala_brandt4':
        def unproject(x):
            return cv2.fisheye.undistortPoints(x, k, d).reshape(-1, 2)

        def project(x):
            return cv2.fisheye.projectPoints(x.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), k, d)[0]
    elif c.get('model', 'pinhole_radtan') == 'pinhole_radtan':
        def unproject(x):
            return cv2.undistortPoints(x, k, d).reshape(-1, 2)

        def project(x):
            return cv2.projectPoints(x, np.zeros(3), np.zeros(3), k, d)[0]
    else:
        raise ValueError('unsupported camera model')
    return unproject, project


def _motion_errors(rig, first, current, translation):
    """Median left reprojection errors for moving camera H0 and fixed cabin H1."""
    ray_l, project_l = _camera(rig['left'])
    ray_r, project_r = _camera(rig['right'])
    left, right = [np.asarray(rig[k]).reshape(4, 4) for k in ('t_b_c0', 't_b_c1')]
    rel = np.linalg.inv(right) @ left
    p = cv2.goodFeaturesToTrack(first[0], 160, .02, 6)
    if p is None or len(p) < 12:
        return None
    # Initialize non-rectified stereo at infinity (large principal point offsets).
    directions = np.column_stack((ray_l(p), np.ones(len(p))))
    guess = project_r(directions @ rel[:3, :3].T).astype(np.float32)
    q, stereo, _ = cv2.calcOpticalFlowPyrLK(first[0], first[1], p, guess,
                                           flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(first[1], first[0], q, p.copy(),
                                               flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    now, tracked, _ = cv2.calcOpticalFlowPyrLK(first[0], current[0], p, None)
    ok = (stereo & reverse & tracked).ravel().astype(bool)
    ok &= np.linalg.norm((back - p).reshape(-1, 2), axis=1) < .75
    if ok.sum() < 12:
        return None
    a = ray_l(p[ok]).T
    b = ray_r(q[ok]).T
    xyz = cv2.triangulatePoints(np.eye(3, 4), rel[:3], a, b).T.astype(float)
    xyz = xyz[:, :3] / np.where(abs(xyz[:, 3:]) > 1e-9, xyz[:, 3:], np.nan)
    moved = xyz - left[:3, :3].T @ translation
    valid = (xyz[:, 2] > .25) & (xyz[:, 2] < 20.) & (moved[:, 2] > .2)
    other = xyz @ rel[:3, :3].T + rel[:3, 3]
    valid &= other[:, 2] > .2
    if valid.sum() < 12:
        return None
    valid[valid] &= (np.linalg.norm(project_l(xyz[valid]) - p[ok][valid], axis=2).ravel() < 1.) & (
        np.linalg.norm(project_r(other[valid]) - q[ok][valid], axis=2).ravel() < 1.)
    if valid.sum() < 12:
        return None
    pred = project_l(moved[valid])
    obs = now[ok][valid]
    return tuple(float(np.median(np.linalg.norm(obs - x, axis=2)))
                 for x in (pred, p[ok][valid]))


class Shadow:
    """One-pass detector. Timestamps in seconds, accelerations in m/s²."""
    def __init__(self, rig):
        self.rig = rig
        self.events = []
        self.unobserved_motion = False
        self.last_force = None
        self.blind_force = None
        self.reset()

    def reset(self):
        self.stage = 'rest'
        self.rest = deque()
        self.view = None
        self.first = None
        self.blind_since = None

    def step(self, t, dt, gyro, acc, pair):
        if np.linalg.norm(gyro) > .05:
            self.unobserved_motion = False
            self.last_force = self.blind_force = None
            self.reset()
            return
        # A blind launch followed by cruise looks just like rest. Do not treat
        # its brake as a fresh launch. Require a new attitude change and rest.
        if self.unobserved_motion:
            return
        force = np.linalg.norm(acc)
        view = _view(pair)
        if view is None and self.stage != 'active':
            if self.blind_force is None:
                self.blind_force = self.last_force if self.last_force is not None else force
            self.unobserved_motion = abs(force - self.blind_force) > .15
            self.reset()
            return
        self.blind_force = None
        self.last_force = force
        if view is None:
            if self.blind_since is None:
                self.blind_since = t - dt
                self.events.append(dict(event='hold', time_s=t))
            if t - self.blind_since > .5:
                self.reset()
                return
        elif self.view is None or (self.view * view).mean(axis=1).min() < .95:
            self.reset()
            self.view = view
        elif self.blind_since is not None:
            self.events.append(dict(event='resume', time_s=t))
            self.blind_since = None
        if self.stage == 'rest':
            if not 8. < np.linalg.norm(acc) < 12.:
                self.reset()
                return
            if self.rest and np.linalg.norm(acc - self.rest[0][1]) > .10:
                if t - self.rest[0][0] < 1.:
                    self.reset()
                    return
                self.base = np.mean([v for _, v in self.rest], axis=0)
                self.base_time = np.mean([stamp for stamp, _ in self.rest])
                self.up = self.base / np.linalg.norm(self.base)
                self.start = t - dt
                self.stage = 'candidate'
                self.v = self.z = 0.
            else:
                self.rest.append((t, acc))
                while t - self.rest[0][0] > 1.5:
                    self.rest.popleft()
                self.first = pair
                return
        delta = acc - self.base
        az = float(delta @ self.up)
        if np.linalg.norm(delta - az * self.up) > .2:
            self.reset()
            return
        self.z += (self.v + az * dt / 2) * dt
        self.v += az * dt
        if self.stage == 'candidate':
            if t - self.start > 1.:
                self.reset()
            elif abs(self.v) > .25 and t - self.start >= .3:
                errors = _motion_errors(self.rig, self.first, pair, self.z * self.up)
                if errors and errors[1] < .5 and errors[0] > errors[1] + 1.:
                    self.events.append(dict(event='enter', time_s=t, h0_px=errors[0],
                                            h1_px=errors[1], onset_s=self.start))
                    self.stage = 'active'
                    self.sign = np.sign(self.v)
                    self.braking = False
                    self.coast = self.coast_bias = 0.
                    self.tail = []
        elif self.stage == 'active':
            # Track only slowly changing offsets during a confirmed coast.
            # Freeze this reference through the brake. Raw integration is unchanged.
            excess = az - self.coast_bias
            if not self.braking:
                if self.coast >= .25 and excess * self.sign < -.15:
                    self.braking = True
                    self.brake_time = t
                elif self.coast < .25:
                    # Latch the coast phase across a gradual brake onset.
                    self.coast = self.coast + dt if abs(az) < .1 else 0.
                elif abs(excess) < .1:
                    self.coast_bias += dt*excess
            if self.braking and view is not None and abs(excess) < .10:
                self.tail.append((t, az))
                if t - self.tail[0][0] >= 1.:
                    # Estimate sensor drift only after the brake. Discard the
                    # transition into rest and do not extrapolate noise as drift.
                    end_time, end_bias = np.mean([x for x in self.tail
                                                 if x[0] - self.tail[0][0] >= .2], axis=0)
                    slope = end_bias / (end_time - self.base_time) if abs(end_bias) > .015 else 0.
                    duration = t - self.start
                    closure = self.v - slope * duration * (.5*(self.start+t) - self.base_time)
                    if abs(closure) < .15:
                        # Integrate with a linear bias and impose zero final speed.
                        dz = self.z - .5*self.v*duration + slope*duration**3/12
                        self.events.append(dict(event='stop', time_s=t, height_m=float(dz),
                                                closure_mps=float(closure)))
                        self.reset()
                        return
            else:
                self.tail.clear()
            if t - self.start > 120. or (self.braking and t - self.brake_time > 6.):
                self.reset()


def _emit(output, packet, correction):
    ts, batch, pair = packet
    output.write(struct.pack('<qI', ts, len(batch)))
    for sample in batch:
        acc = sample[4:]
        if correction is not None:
            acc = acc - correction
        output.write(struct.pack('<q6d', *sample[:4], *acc))
    output.write(pair.tobytes())


def replay(stream, rig, *, relative_stream=None, stats=None):
    """Emit causal events and optionally replay corrected packets with bounded lag."""
    if stream is relative_stream:
        raise ValueError('output must be separate')
    cam = rig['left']
    return replay_packets(_packets(stream, cam['width'], cam['height']), rig,
                          relative_stream=relative_stream, stats=stats)


def replay_packets(packets, rig, *, relative_stream=None, stats=None):
    """Consume synchronized (stamp_ns, IMU records, uint8 stereo pair) tuples."""
    pending = deque()
    shadow = Shadow(rig)
    counts = dict(frames=0, rejected_time=0, ready_frames=0, candidates=0)
    previous = origin = last_imu = None
    for ts, batch, pair in packets:
        counts['frames'] += 1
        if origin is None:
            origin = ts
        t = (ts - origin) * 1e-9
        was_active = shadow.stage == 'active'
        was_rest = shadow.stage == 'rest'
        stamps = [s[0] for s in batch]
        gaps = np.diff(([last_imu] if last_imu is not None else []) + stamps)
        if (not batch or previous is None or not 0 < ts - previous <= 150_000_000
                or abs(stamps[-1] - ts - round(rig['cam_imu_time_offset_s']*1e9)) > 50_000_000
                or np.any((gaps <= 0) | (gaps > 30_000_000))):
            counts['rejected_time'] += 1
            shadow.reset()
            while pending:
                _emit(relative_stream, pending.popleft()[1], None)
        else:
            mean = np.mean([s[1:] for s in batch], axis=0)
            if np.isfinite(mean).all():
                shadow.step(t, (ts-previous)*1e-9, mean[:3], mean[3:], pair)
            else:
                shadow.reset()
            if was_rest and shadow.stage == 'candidate':
                counts['candidates'] += 1
            if shadow.stage == 'rest' and shadow.rest and t - shadow.rest[0][0] >= 1.:
                counts['ready_frames'] += 1
        if was_active and shadow.stage != 'active' and shadow.events[-1]['event'] != 'stop':
            shadow.events.append(dict(event='abort', time_s=t))
            shadow.unobserved_motion = True
        if relative_stream is not None:
            pending.append((t, (ts, batch, pair)))
            # Keep 150 ms of pre-roll, plus the bounded candidate interval.
            # The raw estimator is never stalled or changed by this experiment.
            cutoff = shadow.start if shadow.stage == 'candidate' else t
            while pending and (pending[0][0] < cutoff - .15 or shadow.stage == 'active'):
                _, packet = pending.popleft()
                correction = None
                if shadow.stage == 'active':
                    force = np.mean([s[4:] for s in packet[1]], axis=0)
                    correction = ((force - shadow.base) @ shadow.up) * shadow.up
                _emit(relative_stream, packet, correction)
        previous = ts
        last_imu = stamps[-1] if batch else None
    for _, packet in pending:
        _emit(relative_stream, packet, None)
    if stats is not None:
        stats.update(counts)
    return shadow.events
