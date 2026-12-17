"""Replay the C++ cabin modes and score live poses separately from historical revisions."""
import argparse
import csv
import io
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory, TemporaryFile

import cv2
import numpy as np
import yaml

from replay_cabin import pulse
from check_cabin_controls import euroc, inject
from replay_cabin_shadow import CASES, config, generate

EVENTS = ('none', 'enter', 'hold', 'resume', 'stop', 'abort')
FIELDS = ('case', 'event_sequence', 'enter_s', 'height_m', 'true_m', 'revisions',
          'pre_cm', 'raw_lost', 'live_lost', 'raw_peak_cm', 'live_peak_cm', 'revised_peak_cm',
          'raw_peak_deg', 'live_peak_deg', 'revised_peak_deg', 'unchanged')


def score(case, raw, live, messages, start=2., duration=None, truth=None):
    assert np.array_equal(raw[:, 1], live[:, 1])
    ts = live[:, 1].astype(np.int64)
    indices = {stamp: i for i, stamp in enumerate(ts)}
    corrected = live.copy()
    events = []
    revisions = 0
    enter = height = None
    for line in messages.splitlines():
        parts = line.split()
        if line.startswith('[cabin] '):
            event = EVENTS[int(parts[2])]
            events.append(event)
            if event == 'enter':
                enter = round(int(parts[1])*1e-9-start, 4)
            if event == 'stop':
                height = float(parts[6])
        if line.startswith('[revision] '):
            i = indices[int(parts[1])]
            assert live[i, 3] == 1
            corrected[i, 7:14] = parts[2:]
            revisions += 1
    idx = np.searchsorted(ts, round(start*1e9), side='right') - 1
    end = np.searchsorted(ts, round((start+duration)*1e9), side='right')
    assert 0 <= idx < end

    def metrics(a):
        b = a[idx+1:end]
        valid = b[b[:, 3] == 1]
        lost = len(b)-len(valid)
        if not a[idx, 3] or not len(valid) or np.any(b[:, 4] == 0):
            return lost, None, None
        delta = valid[:, 7:10] - a[idx, 7:10]
        q, q0 = valid[:, 10:14], a[idx, 10:14]
        c = np.abs(q @ q0) / np.linalg.norm(q, axis=1) / np.linalg.norm(q0)
        angle = np.degrees(2*np.arccos(np.clip(c, 0, 1))).max()
        return lost, round(100*np.linalg.norm(delta, axis=1).max(), 3), round(angle, 3)

    a, b, c = map(metrics, (raw, live, corrected))
    return [case, ' '.join(events) or 'none', enter, height, truth, revisions,
            round(np.linalg.norm(live[idx, 7:10])*100, 3) if live[idx, 3] else None,
            a[0], b[0], a[1], b[1], c[1], a[2], b[2], c[2],
            int(np.array_equal(raw[:, 3:23], live[:, 3:23]))]


def run(args, stream, cfg, mode, *, old=False, bias=None):
    cfg['elevator'] = dict(mode=mode)
    stream.seek(0)
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/'rig.yaml'
        path.write_text(yaml.safe_dump(cfg))
        cmd = [args.baseline if old else args.runner, path, args.model]
        if bias:
            cmd.append(bias)
        result = subprocess.run([*cmd, '--threads', '3'], stdin=stream,
                                capture_output=True, check=True)
    return np.loadtxt(io.BytesIO(result.stdout)), result.stderr.decode()


def compare(args, stream, cfg, case, start, duration, truth):
    raw, _ = run(args, stream, cfg, 'off', old=bool(args.baseline))
    live, messages = run(args, stream, cfg, args.mode)
    return score(case, raw, live, messages, start, duration, truth)


def timing(args, out):
    out.writerow(['sequence', 'mode', 'frames', 'mean_ms', 'p50_ms', 'p95_ms', 'max_ms',
                  'over_50_ms', 'same_visual_output', 'entered'])
    for name in ('walk', 'ride'):
        walk = name == 'walk'
        with (args.packets.open('rb') if walk else TemporaryFile()) as stream:
            if not walk:
                generate(stream, .8, 3, 'up', 1051)
            cfg = yaml.safe_load(args.rig.read_text()) if walk else config()
            reference = None
            modes = (['before'] if args.baseline else []) + ['off', 'shadow', 'relative']
            for mode in modes:
                old = mode == 'before'
                data, log = run(args, stream, cfg, 'off' if old else mode, old=old,
                                bias=args.bias if walk else None)
                if reference is None:
                    reference = data
                assert np.array_equal(reference[:, 1], data[:, 1])
                ms = data[:, 23]
                stats = [ms.mean(), *np.percentile(ms, [50, 95]), ms.max()]
                entered = any(line.startswith('[cabin] ') and line.split()[2] == '1'
                              for line in log.splitlines())
                out.writerow([name, mode, len(data), *[round(x, 3) for x in stats],
                              int((ms > 50.).sum()),
                              int(np.array_equal(reference[:, 3:23], data[:, 3:23])), int(entered)])
                sys.stdout.flush()


def static_trials(args):
    cfg = config()
    cfg['rig'] = yaml.safe_load((args.static / 'vio_config.yaml').read_text())['rig']
    for speed in (0., .4, -.4, .8, -.8):
        with TemporaryFile() as stream:
            start = None
            for t, batch, pair in inject(euroc(args.static/'mav0'), speed):
                if start is None:
                    start = t*1e-9 + 2.
                stream.write(struct.pack('<qI', t, len(batch)))
                for m in batch:
                    stream.write(struct.pack('<q6d', *m))
                stream.write(pair.tobytes())
            yield compare(args, stream, cfg, f'inject_{speed}', start, 6., speed*5)


def approach(stream, speed, wait):
    """Drive 1.2 m toward a wall, stop without turning, then ride for 5 s."""
    rng = np.random.default_rng(32051)
    texture = cv2.GaussianBlur(rng.integers(0, 256, (640, 1000), np.uint8), (5, 5), 1.)
    for _ in range(1000):
        x, y = rng.integers([0, 0], [970, 610])
        cv2.rectangle(texture, (x, y), (x+14, y+14), int(rng.integers(2))*255, -1)
    v, u = np.mgrid[:400, :640].astype("float32")
    launch = 5. + wait
    for i in range(1, round(20*(launch+7.))+1):
        ts = i * 50_000_000
        stream.write(struct.pack('<qI', ts, 10))
        for j in range(10):
            stamp = ts - (9-j)*5_000_000
            t = stamp * 1e-9
            s = np.clip((t-2.)/3., 0., 1.)
            # Second derivative of the minimum-jerk forward trajectory.
            forward = 1.2/9. * 60*s*(1.-s)*(1.-2*s)
            vertical = speed * (pulse(t-launch) - pulse(t-launch-4.))
            m = np.array([0., 0., 0., .02, -9.80665-vertical-.06, forward-.01])
            m += rng.normal(0., [.001]*3 + [.025]*3)
            stream.write(struct.pack('<q6d', stamp, *m))
        depth = 3.5 - 1.2*s**3*(10.-15.*s+6.*s*s)
        for baseline in (0., .08):
            x = 500 + 140*(baseline + (u-320)*depth/350)
            y = 320 + 140*(v-200)*depth/350
            image = cv2.remap(texture, x, y, cv2.INTER_LINEAR)
            noise = rng.integers(-3, 4, image.shape, dtype=np.int16)
            stream.write(np.clip(image+noise, 0, 255).astype(np.uint8).tobytes())
    return launch


def approach_trials(args):
    for speed, wait in [(0., 2.), (.8, 2.), (-.8, 2.), (.8, 1.), (.8, .5), (-.8, .5)]:
        with TemporaryFile() as stream:
            launch = approach(stream, speed, wait)
            case = f'forward_{speed}_wait_{wait}'
            yield compare(args, stream, config(), case, launch, 5., speed*4.)


def synthetic_trials(args):
    for case in args.cases or CASES:
        duration, speed, area, blackout, seed = CASES[case]
        with TemporaryFile() as stream:
            generate(stream, speed, duration-2, case, seed, area=area, blackout=blackout)
            truth = None if case in ('outside','unfinished') else round(speed*(duration-1), 4)
            yield compare(args, stream, config(), case, 2., duration, truth)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runner', type=Path, default=Path('build/vio_las2_runner'))
    parser.add_argument('--baseline', type=Path, help='optional older executable for the raw stream')
    parser.add_argument('--model', type=Path, default=Path('bench/hfnet-local.onnx'))
    parser.add_argument('--mode', choices=['shadow', 'relative'], default='relative')
    scenes = parser.add_mutually_exclusive_group()
    scenes.add_argument('--cases', nargs='+', choices=CASES)
    scenes.add_argument('--approach', action='store_true', help='drive forward, stop and ride')
    scenes.add_argument('--static', type=Path, help='stationary ASL stereo recording with vio_config.yaml')
    scenes.add_argument('--packets', type=Path, help='time all modes on a LAS2 file and an ascent')
    parser.add_argument('--rig', type=Path, help='config for --packets')
    parser.add_argument('--bias', type=Path, help='optional IMU bias for --packets')
    args = parser.parse_args()
    if args.packets and not args.rig:
        parser.error('--packets requires --rig')
    cv2.setNumThreads(1)
    out = csv.writer(sys.stdout, lineterminator='\n')
    if args.packets:
        timing(args, out)
        sys.exit(0)
    out.writerow(FIELDS)
    trials = static_trials if args.static else approach_trials if args.approach else synthetic_trials
    for row in trials(args):
        out.writerow(row)
        sys.stdout.flush()
