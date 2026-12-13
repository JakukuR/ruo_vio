#!/usr/bin/env python3
"""Evaluate TUM trajectory output from r680_vio_euroc_runner against EuRoC ground truth."""
import argparse
import csv
import math
from pathlib import Path
import numpy as np


def load_tum(path: Path):
    ts, pos = [], []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            if len(parts) < 8:
                continue
            ts.append(float(parts[0]))
            pos.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return np.asarray(ts, dtype=np.float64), np.asarray(pos, dtype=np.float64)


def load_euroc_gt(path: Path):
    ts, pos = [], []
    with path.open() as f:
        reader = csv.reader(f)
        for row in reader:
            if not row or row[0].startswith('#'):
                continue
            ts.append(int(row[0]) * 1e-9)
            pos.append([float(row[1]), float(row[2]), float(row[3])])
    return np.asarray(ts, dtype=np.float64), np.asarray(pos, dtype=np.float64)


def umeyama_se3(src: np.ndarray, dst: np.ndarray):
    """Rigid SE(3) alignment (no scale) minimizing ||R * src_i + t - dst_i||^2."""
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    xc = src - mu_s
    yc = dst - mu_d
    cov = (yc.T @ xc) / len(src)
    u, _, vt = np.linalg.svd(cov)
    s = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        s[2, 2] = -1.0
    r = u @ s @ vt
    t = mu_d - r @ mu_s
    return r, t


def metric_diagnostics(stamps, offsets, aligned, gt):
    """Decompose rigidly aligned ATE and measure 10 s length and 30 s horizontal drift."""
    vertical = np.sqrt(np.mean((aligned[:, 2] - gt[:, 2]) ** 2))
    horizontal = np.sqrt(np.mean(np.sum((aligned[:, :2] - gt[:, :2]) ** 2, axis=1)))
    result = {'horizontal_rmse_m': float(horizontal), 'vertical_rmse_m': float(vertical),
              'chord_pairs': 0, 'horizontal_drift_pairs': 0}
    # Use actual elapsed time. Gaps in the output must not shorten the interval.
    if np.any(np.diff(stamps) <= 0):
        raise ValueError('Metric diagnostics require strictly increasing timestamps')
    valid = offsets <= 0.003
    times = stamps[valid]

    def pairs(interval):
        end = np.searchsorted(times, times + interval - 1e-4)
        start = np.flatnonzero(end < len(times))
        start = start[abs(times[end[start]] - times[start] - interval) <= 1e-4]
        return start, end[start]

    start, end = pairs(10.)
    if start.size:
        def lengths(positions):
            xyz = positions[valid]
            return np.linalg.norm(xyz[end] - xyz[start], axis=1)

        diff = lengths(aligned) - lengths(gt)
        result.update(chord_pairs=len(start), chord_rmse_m=float(np.sqrt(np.mean(diff ** 2))))

    start, end = pairs(30.)
    if start.size:
        # Keep the one global rigid alignment. Fitting yaw to each interval
        # would hide accumulated direction error in the displacement vector.
        xy_error = aligned[valid, :2] - gt[valid, :2]
        drift = xy_error[end] - xy_error[start]
        result.update(horizontal_drift_pairs=len(start),
                      horizontal_drift_rmse_m=float(np.sqrt(np.mean(np.sum(drift ** 2, axis=1)))))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('est_tum', type=Path)
    parser.add_argument('gt_csv', type=Path)
    parser.add_argument('--max-dt', type=float, default=0.02)
    parser.add_argument('--diagnostics', action='store_true',
                        help='Report horizontal and vertical RMSE, 10 s length and 30 s horizontal drift')
    args = parser.parse_args()

    est_t, est_p = load_tum(args.est_tum)
    gt_t, gt_p = load_euroc_gt(args.gt_csv)
    if len(est_t) < 5:
        raise SystemExit(f'Too few estimated poses: {len(est_t)}')

    # Nearest-timestamp association.
    idx = np.searchsorted(gt_t, est_t)
    matched_est, matched_gt = [], []
    stamps, offsets = [], []
    for k, i in enumerate(idx):
        best_i = None
        best_dt = args.max_dt
        for cand in (i - 1, i):
            if 0 <= cand < len(gt_t):
                dt = abs(gt_t[cand] - est_t[k])
                if dt < best_dt:
                    best_dt = dt
                    best_i = cand
        if best_i is not None:
            matched_est.append(est_p[k])
            matched_gt.append(gt_p[best_i])
            if args.diagnostics:
                stamps.append(est_t[k])
                offsets.append(best_dt)

    p_est = np.asarray(matched_est)
    p_gt = np.asarray(matched_gt)
    if len(p_est) < 5:
        raise SystemExit(f'Too few associated poses: {len(p_est)}')

    r, t = umeyama_se3(p_est, p_gt)
    p_aligned = (r @ p_est.T).T + t
    errs = np.linalg.norm(p_aligned - p_gt, axis=1)
    path_len = float(np.sum(np.linalg.norm(np.diff(p_gt, axis=0), axis=1)))
    rmse = math.sqrt(float(np.mean(errs ** 2)))

    print(f'Matched poses : {len(p_est)} / {len(est_t)}')
    print(f'GT path length: {path_len:.2f} m')
    print(f'ATE RMSE      : {rmse:.4f} m ({100.0 * rmse / max(path_len, 1e-6):.2f}% of path)')
    print(f'ATE Mean      : {float(np.mean(errs)):.4f} m')
    print(f'ATE Median    : {float(np.median(errs)):.4f} m')
    print(f'ATE Max       : {float(np.max(errs)):.4f} m')

    if args.diagnostics:
        values = metric_diagnostics(np.asarray(stamps), np.asarray(offsets), p_aligned, p_gt)
        print(f"Horizontal RMSE: {values['horizontal_rmse_m']:.5f} m")
        print(f"Vertical RMSE : {values['vertical_rmse_m']:.5f} m")
        if values['chord_pairs']:
            print(f"10 s chord RMSE: {values['chord_rmse_m']:.5f} m ({values['chord_pairs']} pairs)")
        else:
            print('10 s chord RMSE unavailable (no matching intervals)')
        if values['horizontal_drift_pairs']:
            print(f"30 s XY drift RMSE: {values['horizontal_drift_rmse_m']:.5f} m "
                  f"({values['horizontal_drift_pairs']} pairs)")
        else:
            print('30 s XY drift RMSE unavailable (no matching intervals)')


if __name__ == '__main__':
    main()
