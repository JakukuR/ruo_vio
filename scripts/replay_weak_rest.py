"""Compare HF-Direct before/after on identical stops, departures and moving starts."""
import argparse
import csv
from pathlib import Path
import struct
import sys
from tempfile import TemporaryFile

import cv2
import numpy as np
import yaml

from check_cabin_controls import euroc

from replay_cabin_cpp import config, generate, run
from replay_slow_yaw import packets


def drive(stream, area, travel=.4, seed=8219, rolling=False):
    """Planar wall at 3.5 m. Travel sideways, wait three seconds, return."""
    rng = np.random.default_rng(seed)
    texture = cv2.GaussianBlur(rng.integers(0, 256, (400, 800), np.uint8), (5, 5), 1.)
    for _ in range(480):
        x, y = rng.integers([0, 0], [770, 370])
        cv2.rectangle(texture, (x, y), (x+16, y+16), int(rng.integers(2))*255, -1)
    if area < 1.:
        w, h = int(320*np.sqrt(area)), int(200*np.sqrt(area))
        wall = np.full_like(texture, 128)
        patch = np.s_[200-h:200+h, 400-w:400+w]
        wall[patch] = texture[patch]
        texture = wall
    truth = []
    for i in range(1, 61 if rolling else 301):
        stamp = i*50_000_000
        stream.write(struct.pack('<qI', stamp, 10))
        for j in range(10):
            ts = stamp-(9-j)*5_000_000
            t = ts*1e-9
            if rolling:
                x, accel = travel*t, 0.
            else:
                # Half cosine ramps on [2,6] and [9,13]. Both ends have zero velocity.
                x = accel = 0.
                for start, distance in ((2., travel), (9., -travel)):
                    phase = (t-start)/4.
                    c = np.cos(np.pi*min(1., max(phase, 0.)))
                    x += .5*distance*(1.-c)
                    if 0 < phase <= 1.:
                        accel += .5*distance*(np.pi/4)**2*c
            m = np.array([0., 0., 0., .02+accel, -9.86665, -.01])
            m += rng.normal(0., [.001]*3+[.025]*3)
            stream.write(struct.pack('<q6d', ts, *m))
        truth.append(x)
        for baseline in (0., .08):
            # A subpixel shift with the correct 8 px disparity in both eyes.
            shift = 80 + (x+baseline)*100.
            image = cv2.getRectSubPix(texture, (640, 400), (319.5+shift, 199.5))
            noise = rng.integers(-3, 4, image.shape, dtype=np.int16)
            stream.write(np.clip(image+noise, 0, 255).astype(np.uint8).tobytes())
    return np.asarray(truth)


def recording(stream, root, area, cold):
    """Keep the original timing, IMU and stereo calibration; feather the synthetic mask."""
    cfg = config()
    cfg['rig'] = yaml.safe_load((root / 'vio_config.yaml').read_text())['rig']
    mask = None
    for i, (stamp, batch, pair) in enumerate(euroc(root / 'mav0')):
        if cold and i < 20:
            # Start a second into the recording without the original IMU pre-roll.
            continue
        if area < 1.:
            if mask is None:
                h, w = pair.shape[1:]
                y, x = np.mgrid[:h, :w]
                dist = np.maximum(abs((x+.5)/w-.5), abs((y+.5)/h-.5))
                mask = np.clip((.5*np.sqrt(area)-dist)*min(w, h)/8., 0., 1.).astype(np.float32)
            pair = np.rint(128.+(pair.astype(np.float32)-128.)*mask).astype(np.uint8)
        stream.write(struct.pack('<qI', stamp, len(batch)))
        for m in batch:
            stream.write(struct.pack('<q6d', *m))
        stream.write(pair.tobytes())
    return cfg


def metrics(data, kind, truth):
    valid = data[:, 3] == 1
    if not valid.any():
        return [None, len(data)] + [None]*6
    first = np.flatnonzero(valid)[0]
    xyz = data[:, 7:10]

    def peak(start, end):
        mask = valid[start:end]
        if not len(mask) or not mask[0]:
            return None
        return round(1000*np.linalg.norm(xyz[start:end][mask]-xyz[start], axis=1).max(), 3)

    def distance(i, j):
        if not valid[i] or not valid[j]:
            return None
        return round(1000*np.linalg.norm(xyz[j]-xyz[i]), 3)

    result = [round(data[first, 1]*1e-9, 3), int((~valid[first:]).sum())]
    if kind == 'drive':
        return result + [peak(first, 40), distance(39, 119), peak(119, 180),
                         distance(179, 259), peak(259, 300), distance(39, 299)]
    if kind == 'rolling':
        expected = abs(truth[-1]-truth[first])*1000
        actual = distance(first, -1)
        return result + [None, actual, None, None, None,
                         None if actual is None else round(abs(expected-actual), 3)]
    return result + [peak(first, 40 if kind == 'control' else len(data)),
                     None, None, None, None, None]


def cases(group):
    if group == 'recording':
        for area in (1., .2, .08, .03):
            yield f'recording_{area}', 'recording', (area,)
    if group == 'static':
        for seed in (1051, 8781, 2309, 4487, 7321):
            for area in (.03, .05, .08, 1.):
                yield f'wall_{area}_{seed}', 'static', (area, seed)
    if group == 'drive':
        for area in (.03, .08, 1.):
            for distance in (.4, -.4):
                yield f'drive_{area}_{distance}', 'drive', (area, distance)
            for speed in (.1, -.2):
                yield f'rolling_{area}_{speed}', 'rolling', (area, speed)
        for seed in (5020, 7204, 9531, 3934):
            for distance in (.4, -.4):
                yield f'drive_0.03_{distance}_{seed}', 'drive', (.03, distance, seed)
    if group == 'control':
        for depth in (3.5, 6., 10.):
            for yaw, travel in ((.016, 0.), (-.016, 0.), (0., .4), (.016, -.28)):
                yield f'control_{depth}_{yaw}_{travel}', 'control', (yaw, travel, depth)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--runner', type=Path, default=Path('build/vio_las2_runner'))
    parser.add_argument('--model', type=Path, default=Path('bench/hfnet-local.onnx'))
    parser.add_argument('--group', choices=('static', 'drive', 'control', 'recording'), required=True)
    parser.add_argument('--shard', type=int, nargs=2, default=(0, 1), metavar=('INDEX', 'COUNT'),
                        help='run one zero-based shard of the group')
    parser.add_argument('--recording', type=Path, help='stationary ASL stereo directory')
    parser.add_argument('--cold', action='store_true', help='skip first 20 recorded stereo packets')
    args = parser.parse_args()
    if args.group == 'recording' and not args.recording:
        parser.error('recording group requires --recording')
    index, count = args.shard
    if not 0 <= index < count:
        parser.error('shard must be a valid zero-based index')
    cv2.setNumThreads(1)
    names = ('init_s', 'lost', 'startup_mm', 'outbound_mm', 'park_mm',
             'return_mm', 'final_park_mm', 'end_error_mm')
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(['case', 'identical']+[f'{mode}_{field}' for mode in ('old','new') for field in names])
    for name, kind, params in list(cases(args.group))[index::count]:
        with TemporaryFile() as stream:
            truth = None
            cfg = config()
            if kind == 'recording':
                cfg = recording(stream, args.recording, *params, cold=args.cold)
                if args.cold:
                    name = 'cold_' + name
            elif kind == 'static':
                area, seed = params
                generate(stream, 0., 0., 'static', seed, area=area)
            elif kind == 'control':
                yaw, travel, depth = params
                packets(stream, yaw, 0., 0., travel, depth)
            else:
                truth = drive(stream, *params, rolling=kind == 'rolling')
            old, new = [run(args, stream, cfg, 'off', old=flag)[0] for flag in (True, False)]
            assert np.array_equal(old[:, 1], new[:, 1])
            same = int(np.array_equal(old[:, 3:23], new[:, 3:23]))
            if kind == 'recording':
                for sequence in (old, new):
                    sequence[:, 1] -= sequence[0, 1]
            out.writerow([name, same, *metrics(old, kind, truth), *metrics(new, kind, truth)])
            sys.stdout.flush()


if __name__ == '__main__':
    main()
