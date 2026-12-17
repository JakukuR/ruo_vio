"""Compare raw and bounded-delay cabin-relative HF-Direct on identical input."""
import argparse
import csv
import io
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory, TemporaryFile
import time

import cv2
import numpy as np
import yaml

from cabin_shadow import replay
from replay_cabin import config, generate

# Duration includes launch and braking. Each clip has another 2 s rest at each end.
# No ride boundaries or test labels are passed to the detector.
CASES = {
    'up': (5, .8, 1., None, 1051),
    'down': (5, -.8, 1., None, 1052),
    'slow': (4, -.4, 1., None, 1054),
    'bias': (5, .8, 1., None, 1055),
    'trapezoid': (9, -1.1, .05, None, 2981),
    'long_bias': (30, .8, .08, None, 2821),
    'bump': (5, 0., 1., None, 2982),
    'small': (30, .8, .03, None, 1051),
    'long': (60, .8, .03, None, 1051),
    'panel': (60, .8, .08, None, 1051),
    'brief': (6, .8, 1., (75, 80), 1211),
    'obscured': (6, .8, 1., (75, 105), 1211),
    'static': (5, 0., .03, None, 1051),
    'outside': (5, .8, 1., None, 1057),
    'blind_launch': (5, .8, 1., (38, 65), 1059),
    'dark': (5, .8, 1., (40, 140), 1059),
    'unfinished': (5, .8, 1., None, 1058),
}


def run(args, cfg, stream):
    stream.seek(0)
    result = subprocess.run([args.runner, cfg, args.model, '--threads', '3'], stdin=stream,
                            stdout=subprocess.PIPE, check=True)
    a = np.loadtxt(io.BytesIO(result.stdout))
    if not a[39, 3] or np.any(a[40:, 4] == 0):
        return [int((a[40:-40, 3]==0).sum()), None, None, None]
    b = a[40:-40]
    valid = b[b[:, 3] == 1]
    peak = np.linalg.norm(valid[:, 7:10] - a[39, 7:10], axis=1).max() * 100
    pre = np.linalg.norm(a[39, 7:10]) * 100
    q = valid[:, 10:14]
    q0 = a[39, 10:14]
    cos_half = abs(q @ q0) / np.linalg.norm(q, axis=1) / np.linalg.norm(q0)
    angle = np.degrees(2*np.arccos(np.clip(cos_half, 0, 1))).max()
    return [len(b)-len(valid), round(peak, 3), round(pre, 3), round(angle, 3)]


def evaluate(args, cfg, case):
    duration, speed, area, blackout, seed = CASES[case]
    with TemporaryFile() as raw, TemporaryFile() as adjusted:
        generate(raw, speed, duration-2, case, seed, area=area, blackout=blackout)
        raw.seek(0)
        rig = config()['rig']
        start = time.perf_counter()
        events = replay(raw, rig, relative_stream=adjusted)
        ms = (time.perf_counter() - start) * 1000 / (20*(duration+4))
        enter = next((e for e in events if e['event'] == 'enter'), {})
        stop = next((e for e in events if e['event'] == 'stop'), {})
        truth = None if case in ('outside', 'unfinished') else speed * (duration-1)
        result = [case, duration, ' '.join(e['event'] for e in events) or 'none',
                  round(enter['time_s']-1.95, 3) if enter else None,
                  round(stop['time_s']-duration-1.95, 3) if stop else None,
                  round(enter['h0_px'], 3) if enter else None,
                  round(enter['h1_px'], 3) if enter else None,
                  round(truth, 3) if truth is not None else None,
                  round(stop['height_m'], 4) if stop else None, round(ms, 3)]
        if not args.detect_only and enter and case != 'outside':
            result.extend(run(args, cfg, raw))
            result.extend(run(args, cfg, adjusted))
        else:
            result.extend([None]*8)
        return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runner', type=Path, default=Path('build/vio_las2_runner'))
    parser.add_argument('--model', type=Path, default=Path('bench/hfnet-local.onnx'))
    parser.add_argument('--detect-only', action='store_true')
    parser.add_argument('--cases', nargs='+', choices=CASES)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['case', 'seconds', 'events', 'enter_delay_s', 'stop_delay_s', 'H0_px', 'H1_px',
                     'true_m', 'height_m', 'replay_ms_per_frame', 'raw_invalid', 'raw_peak_cm',
                     'raw_pre_cm', 'raw_peak_deg', 'adjusted_invalid', 'adjusted_peak_cm',
                     'adjusted_pre_cm', 'adjusted_peak_deg'])
    with TemporaryDirectory() as tmp:
        cfg = Path(tmp)/'rig.yaml'
        cfg.write_text(yaml.safe_dump(config()))
        for case in args.cases or CASES:
            writer.writerow(evaluate(args, cfg, case))
            sys.stdout.flush()
