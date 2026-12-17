"""Check shadow triggers on ordinary EuRoC sequences or an unmodified paired packet log."""
import argparse
import csv
from pathlib import Path
import sys

import cv2
import numpy as np
import yaml

from cabin_shadow import replay, replay_packets
from replay_imu_cadence import records
from replay_cabin import pulse


def euroc(root):
    # V2_03 has unequal camera lists. Only exact stereo pairs are observations.
    right = dict(records(root, 'cam1'))
    imu = iter(records(root, 'imu0'))
    sample = next(imu, None)
    for stamp, name in records(root, 'cam0'):
        if stamp not in right:
            continue
        ts = int(stamp)
        batch = []
        while sample and int(sample[0]) <= ts:
            batch.append((int(sample[0]), *map(float, sample[1:7])))
            sample = next(imu, None)
        eyes = [cv2.imread(str(root / cam / 'data' / file), 0)
                for cam, file in [('cam0', name), ('cam1', right[stamp])]]
        if any(img is None for img in eyes):
            raise ValueError(f'missing image at {stamp}')
        yield ts, batch, np.stack(eyes)


def inject(frames, speed):
    """Stationary ASL clip only. Preserve original images, IMU noise and timing."""
    reference = []
    first = None
    up = None
    for t, batch, pair in frames:
        if first is None:
            first = t
        if t - first < 1_000_000_000:
            reference.extend(row[4:] for row in batch)
            yield t, batch, pair
            continue
        if up is None:
            up = np.mean(reference, axis=0)
            if not 8. < np.linalg.norm(up) < 12.:
                raise ValueError('invalid static reference')
            up /= np.linalg.norm(up)
        modified = []
        for sample in batch:
            phase = (sample[0]-first)*1e-9 - 2.
            a = speed*(pulse(phase) - pulse(phase-5.))
            modified.append((*sample[:4], *(sample[4:] + a*up)))
        yield t, modified, pair


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('inputs', nargs='+', type=Path)
    parser.add_argument('--inject-mps', type=float, help='simulate 5*speed metres on static ASL input')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    rig = yaml.safe_load(args.config.read_text())['rig']
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['sequence', 'frames', 'rejected_time_or_first', 'ready_frames', 'candidates',
                     'entries', 'events'])
    for source in args.inputs:
        stats = {}
        name = source.name
        if source.is_dir():
            frames = euroc(source/'mav0')
            if args.inject_mps is not None:
                frames = inject(frames, args.inject_mps)
                name += f'_injected_{args.inject_mps:g}mps'
            events = replay_packets(frames, rig, stats=stats)
        else:
            if args.inject_mps is not None:
                parser.error('injection requires an ASL directory')
            with source.open('rb') as stream:
                events = replay(stream, rig, stats=stats)
        writer.writerow([name, stats['frames'], stats['rejected_time'], stats['ready_frames'],
                         stats['candidates'], sum(e['event']=='enter' for e in events), events])
        sys.stdout.flush()
