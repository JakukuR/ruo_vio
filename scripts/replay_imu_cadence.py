#!/usr/bin/env python3
"""Pace EuRoC packets on the sensor clock and measure stdout inter-arrivals."""
import argparse
import csv
from pathlib import Path
import struct
import subprocess
import threading
import time

import cv2
import numpy as np


def records(root, name):
    with (root / name / 'data.csv').open() as file:
        return [r for r in csv.reader(file) if r and not r[0].startswith('#')]


def packets(root, split, frames):
    imu = records(root, 'imu0')
    i = 0
    for l, r in zip(records(root, 'cam0')[:frames], records(root, 'cam1')):
        ts = int(l[0])
        assert ts == int(r[0]), 'expect synchronized stereo'
        batch = []
        while i < len(imu) and int(imu[i][0]) <= ts:
            t = int(imu[i][0])
            sample = struct.pack('<q6d', t, *map(float, imu[i][1:7]))
            if split:
                yield t, struct.pack('<qI', t, 0x80000001) + sample
            else:
                batch.append(sample)
            i += 1
        pixels = b''.join(cv2.imread(str(root / c / 'data' / row[1]), 0).tobytes()
                          for c, row in [('cam0', l), ('cam1', r)])
        yield ts, struct.pack('<qI', ts, len(batch)) + b''.join(batch) + pixels


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('runner')
    p.add_argument('config')
    p.add_argument('model')
    p.add_argument('mav0', type=Path)
    p.add_argument('--frames', type=int, default=100)
    p.add_argument('--split', action='store_true')
    args = p.parse_args()
    data = list(packets(args.mav0, args.split, args.frames))
    arrivals = []
    with subprocess.Popen([args.runner, args.config, args.model, '--async-imu-odom'],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        def collect():
            for line in proc.stdout:
                if line.startswith(b'I '):
                    arrivals.append((time.monotonic_ns(), int(line.split()[1])))

        reader = threading.Thread(target=collect)
        reader.start()
        start = time.monotonic_ns()
        for stamp, payload in data:
            delay = stamp - data[0][0] + start - time.monotonic_ns()
            if delay > 0:
                time.sleep(delay * 1e-9)
            proc.stdin.write(payload)
            proc.stdin.flush()
        proc.stdin.close()
        reader.join()
        if proc.wait() or len(arrivals) < 2:
            raise RuntimeError('runner failed or insufficient predictions')
    deltas = np.diff(np.array(arrivals), axis=0) * 1e-6
    assert np.all(deltas[:, 1] > 0), 'non-monotonic output timestamps'
    print('I records', len(arrivals))
    for name, values in zip(['arrival', 'timestamp'], deltas.T):
        print(name, 'P50/P95/P99/max ms', np.percentile(values, [50, 95, 99, 100]))


if __name__ == '__main__':
    main()
