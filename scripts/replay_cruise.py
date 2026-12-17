"""Compare metric motion on the same time interval, including lateral and axial starts."""
import argparse
import csv
from pathlib import Path
import struct
import sys
from tempfile import TemporaryFile

import cv2
import numpy as np

from replay_weak_rest import config, drive, run


def plane(stream, speed, kind, seed, area):
    """A level rig facing a plane. Braking is a smooth one-second velocity ramp."""
    rng = np.random.default_rng(seed)
    image = cv2.GaussianBlur(rng.integers(0, 256, (640, 1160), np.uint8), (5, 5), 1.)
    for _ in range(840):
        x, y = rng.integers([0, 0], [1140, 620])
        cv2.rectangle(image, (x, y), (x+14, y+14), int(rng.integers(2))*255, -1)
    v, u = np.mgrid[:400, :640].astype("float32")
    foreground = kind in ('foreground', 'late_foreground')
    if foreground:
        background = cv2.GaussianBlur(np.random.default_rng(seed+1).integers(
            0, 256, (400, 644), np.uint8), (5, 5), 1.)
    truth = []
    for i in range(1, 101 if kind == 'brake' else 61):
        stamp = i*50_000_000
        stream.write(struct.pack('<qI', stamp, 10))
        for j in range(10):
            ts = stamp - (9-j)*5_000_000
            t = ts*1e-9
            distance, accel = speed*t, 0.
            if kind == 'brake' and t > 2.:
                s = min(t-2., 1.)
                distance = speed*(2.+.5*s+.5*np.sin(np.pi*s)/np.pi)
                accel = -.5*np.pi*speed*np.sin(np.pi*s)
            yaw = speed if kind == 'turn' else 0.
            m = np.array([0., -yaw, 0., .02+accel, -9.86665, -.01])
            m += rng.normal(0., [.001]*3 + [.025]*3)
            stream.write(struct.pack('<q6d', ts, *m))
        sideways = distance if kind == 'brake' else 0.
        forward = distance if kind == 'forward' else 0.
        truth.append([forward, -sideways, 0.])
        c, s = np.cos(yaw*t), np.sin(yaw*t)
        for baseline in (0., .08):
            ray = (u-320)/350.
            depth = (3.5-forward-s*baseline)/(s*ray+c)
            x = 580 + 120*(sideways+c*baseline+depth*(c*ray-s))
            y = 320 + 120*depth*(v-200)/350.
            view = cv2.remap(image, x, y, cv2.INTER_LINEAR)
            if foreground:
                # Camera fixed. A textured panel at 3.5 m slides left in front
                # of a wall at 7 m. The panel disparity is 8 px, the wall 4 px.
                shift = 100.*speed*max(0., t-(1. if kind == 'late_foreground' else 0.))
                xp = u+shift+100.*baseline
                panel = cv2.remap(image, 196+1.2*xp, y, cv2.INTER_LINEAR)
                if area < 1.:
                    extent = np.sqrt(area)
                    mask = (np.abs(xp-335) < 320*extent) & (np.abs(v-200) < 200*extent)
                    offset = round(50*baseline)
                    view = np.where(mask, panel, background[:, offset:offset+640])
                else:
                    view = panel
            noise = rng.integers(-3, 4, view.shape, dtype=np.int16)
            stream.write(np.clip(view+noise, 0, 255).astype(np.uint8).tobytes())
    return np.asarray(truth)


def trials(group):
    if group == 'foreground':
        for kind in ('foreground', 'late_foreground'):
            for area in (.25, .5, .75, 1.):
                yield kind, area, .1, 4971
    elif group == 'side':
        for area in (1., .08, .03):
            for speed in (.01, -.015, .02, .03, .05, .1, -.2):
                yield group, area, speed, 8219
    elif group == 'extra':
        for area in (1., .03):
            for speed in (-.02, -.05, -.1, .2):
                for seed in (7723, 3490):
                    yield 'side', area, speed, seed
    else:
        for kind in ('forward', 'brake', 'turn'):
            speeds = (.003, -.016, .05) if kind == 'turn' else (.02, .05, .1, -.2)
            for speed in speeds:
                yield kind, 1., speed, 4971


def score(data, truth, start, end):
    valid = data[:, 3] == 1
    if not valid.any():
        return [None, len(data), None, None, None, None]
    first = np.flatnonzero(valid)[0]
    xyz = data[:, 7:10]
    result = [round(data[first, 1]*1e-9, 4), int((~valid[first:]).sum())]
    if not (valid[start] and valid[end]):
        return result + [None]*4
    delta = xyz[end]-xyz[start]
    err = np.linalg.norm(delta-(truth[end]-truth[start]))
    rest = None
    if end < len(data)-1 and valid[end:].all():
        rest = round(1000*np.linalg.norm(xyz[end:]-xyz[end], axis=1).max(), 3)
    return result + [round(1000*delta[0], 3), round(-1000*delta[1], 3), round(1000*err, 3), rest]


def timing(args, out):
    out.writerow(['area', 'right_mps', 'runner', 'frames', 'mean_ms', 'p95_ms', 'max_ms', 'over_50_ms'])
    for area in (1., .03):
        for speed in (.02, .1):
            with TemporaryFile() as stream:
                drive(stream, area, speed, rolling=True)
                for mode in ('old', 'new'):
                    data, _ = run(args, stream, config(), 'off', old=mode == 'old')
                    ms = data[:, 23]
                    out.writerow([area, speed, mode, len(ms), round(ms.mean(), 3),
                                  round(np.percentile(ms, 95), 3), ms.max(), (ms > 50).sum()])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--runner', type=Path, default=Path('build/vio_las2_runner'))
    parser.add_argument('--model', type=Path, default=Path('bench/hfnet-local.onnx'))
    parser.add_argument('--group', choices=('side', 'extra', 'controls', 'timing', 'foreground'), required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    out = csv.writer(sys.stdout, lineterminator='\n')
    if args.group == 'timing':
        return timing(args, out)
    fields = ['init_s', 'lost', 'forward_mm', 'right_mm', 'error_mm', 'stop_peak_mm']
    out.writerow(['kind', 'area', 'speed_si', 'seed', 'start_s', 'travel_mm', 'identical']
                 + [tag+'_'+field for tag in ('old','new') for field in fields])
    for kind, area, speed, seed in trials(args.group):
        with TemporaryFile() as stream:
            if kind == 'side':
                x = drive(stream, area, speed, seed, rolling=True)
                truth = np.zeros((len(x), 3))
                truth[:, 1] = -x
            else:
                truth = plane(stream, speed, kind, seed, area)
            old, new = [run(args, stream, config(), 'off', old=flag)[0] for flag in (True, False)]
            assert np.array_equal(old[:, 1], new[:, 1]) and len(new) == len(truth)
            shared = np.flatnonzero((old[:60, 3] == 1) & (new[:60, 3] == 1))
            start = shared[0] if len(shared) else 0
            same = int(np.array_equal(old[:, 3:23], new[:, 3:23]))
            out.writerow([kind, area, speed, seed, round(new[start, 1]*1e-9, 3),
                          round(1000*np.linalg.norm(truth[59]-truth[start]), 3), same,
                          *score(old, truth, start, 59), *score(new, truth, start, 59)])
            sys.stdout.flush()


if __name__ == '__main__':
    main()
