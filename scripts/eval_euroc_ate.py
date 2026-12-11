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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('est_tum', type=Path)
    parser.add_argument('gt_csv', type=Path)
    parser.add_argument('--max-dt', type=float, default=0.02)
    args = parser.parse_args()

    est_t, est_p = load_tum(args.est_tum)
    gt_t, gt_p = load_euroc_gt(args.gt_csv)
    if len(est_t) < 5:
        raise SystemExit(f'Too few estimated poses: {len(est_t)}')

    # Nearest-timestamp association.
    idx = np.searchsorted(gt_t, est_t)
    matched_est, matched_gt = [], []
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


if __name__ == '__main__':
    main()
