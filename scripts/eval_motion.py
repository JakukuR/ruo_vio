#!/usr/bin/env python3
"""Measure changes in the speed of a published TUM position trajectory."""
import argparse
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trajectory', type=Path)
    args = parser.parse_args()
    samples = np.loadtxt(args.trajectory, usecols=(0, 1, 2, 3), ndmin=2)
    if len(samples) < 3 or not np.isfinite(samples).all():
        parser.error('expected at least three finite timestamped positions')
    intervals = np.diff(samples[:, 0])
    if np.any(intervals <= 0):
        parser.error('timestamps must be strictly increasing')
    speeds = np.linalg.norm(np.diff(samples[:, 1:], axis=0), axis=1) / intervals
    changes = np.abs(np.diff(speeds))
    print(f'poses={len(samples)} med_dv_mps={np.median(changes):.4f} '
          f'p95_dv_mps={np.percentile(changes, 95):.4f} max_dv_mps={changes.max():.4f} '
          f'spikes_gt_1.5={np.count_nonzero(changes > 1.5)} end_z_m={samples[-1, 3]:.3f}')


if __name__ == '__main__':
    main()
