#!/usr/bin/env python3
"""Score a complete set of locked runs. This script never invokes a VIO runner."""
import argparse
import csv
from functools import reduce
import json
from pathlib import Path

import numpy as np

from benchmark_hf_direct import relative_motion
from eval_euroc_ate import load_euroc_gt, load_tum, metric_diagnostics, umeyama_se3
from replay_frozen_euroc import LOCK, digest

RUN_FIELDS = ('valid', 'lost', 'invalid_ratio', 'init_s', 'recoveries', 'mean_recovery_s',
              'reloc_entries', 'reloc_successes', 'inertial_restarts', 'segments',
              'hfnet_inferences', 'hfnet_failures', 'imu_timing_resets',
              'avg_frontend_ms', 'avg_backend_ms', 'avg_frame_ms',
              'frame_p50_ms', 'frame_p99_ms')
METRICS = ('ate_cm', 'common_ate_cm', 'xy_cm', 'z_cm', 'xy_drift30_cm', 'xy_pairs',
           'chord10_cm', 'chord_pairs', 'scale_error_pct', 'pairs', 'rpe_median_mm',
           'rpe_rmse_mm', 'rotation_rmse_deg')


def associate(times, positions, gt_times, gt_positions):
    """Same association as eval_euroc_ate.py, with ties going to the earlier sample."""
    if len(gt_times) < 2 or np.any(np.diff(gt_times) <= 0):
        raise ValueError('Need strictly increasing ground truth timestamps')
    if np.any(np.diff(times) <= 0) or not np.isfinite(positions).all():
        raise ValueError('Invalid trajectory')
    idx = np.searchsorted(gt_times, times).clip(1, len(gt_times) - 1)
    idx -= abs(gt_times[idx - 1] - times) <= abs(gt_times[idx] - times)
    offsets = abs(times - gt_times[idx])
    use = offsets < .02
    return times[use], positions[use], gt_positions[idx[use]], offsets[use]


def rigid_errors(x, y):
    r, t = umeyama_se3(x, y)
    aligned = x @ r.T + t
    rmse_cm = 100. * np.sqrt(np.mean(np.sum((aligned - y) ** 2, axis=1)))
    return aligned, rmse_cm


def error_metrics(data, common):
    stamps, x, y, offsets = data
    if len(stamps) < 5:
        return {}
    pred, rmse = rigid_errors(x, y)
    result = dict(ate_cm=rmse)
    if len(common) >= 5:
        keep = np.searchsorted(stamps, common)
        result['common_ate_cm'] = rigid_errors(x[keep], y[keep])[1]
    # Positive means the estimated trajectory has larger spatial extent.
    # Never apply this diagnostic scale to the evaluated positions.
    radius_gt = np.linalg.norm(y - y.mean(axis=0))
    if radius_gt > 1e-9:
        radius_est = np.linalg.norm(x - x.mean(axis=0))
        result['scale_error_pct'] = 100. * (radius_est / radius_gt - 1.)
    diag = metric_diagnostics(stamps, offsets, pred, y)
    result.update(xy_cm=100. * diag['horizontal_rmse_m'], z_cm=100. * diag['vertical_rmse_m'],
                  xy_pairs=diag['horizontal_drift_pairs'], chord_pairs=diag['chord_pairs'])
    if result['xy_pairs']:
        result['xy_drift30_cm'] = 100. * diag['horizontal_drift_rmse_m']
    if result['chord_pairs']:
        result['chord10_cm'] = 100. * diag['chord_rmse_m']
    return result


def verify_complete(folder, lock):
    """Do not open the reference until every run has a verified log and trajectory."""
    for seq, order in lock['sequence_order'].items():
        for case in lock['cases']:
            for label in order:
                name = f'{seq}-{case}-{label}'
                prefix = folder / name
                meta = json.loads(prefix.with_suffix('.json').read_text())
                if (meta['runner_sha256'] != lock['inputs'][label]['runner_sha256']
                        or (meta['sequence'], meta['case'], meta['version']) != (seq, case, label)
                        or any(digest(prefix.with_suffix('.' + ext)) != meta[ext + '_sha256']
                               for ext in ('log', 'tum'))):
                    raise ValueError(f'Unexpected provenance for {name}')


def score(folder, root, lock):
    verify_complete(folder, lock)
    for seq, order in lock['sequence_order'].items():
        reference = root / seq / 'mav0/state_groundtruth_estimate0/data.csv'
        gt = load_euroc_gt(reference)
        for case in lock['cases']:
            group = []
            for label in lock['inputs']:
                name = f'{seq}-{case}-{label}'
                log = (folder / (name + '.log')).read_text()
                summary = next(s for s in log.splitlines() if s.startswith('Processed '))
                fields = dict(p.split('=', 1) for p in summary.split(', ')[1:] if '=' in p)
                row = dict(sequence=seq, case=case, version=label,
                           order=1 + order.index(label) if case == 'normal' else '',
                           frames=int(summary.split()[1]))
                row.update({k: fields[k] for k in RUN_FIELDS})
                tum = folder / (name + '.tum')
                t, x = load_tum(tum)
                if len(t) != int(fields['valid']):
                    raise ValueError(f'Inconsistent output length for {name}')
                data = associate(t, x, *gt)
                row['matched'] = len(data[0])
                group.append((row, tum, data))
            common = reduce(np.intersect1d, (d[0] for _, _, d in group))
            intact = all(int(r['segments']) == 1 for r, _, _ in group)
            for row, tum, data in group:
                row['common_matches'] = len(common) if intact else 0
                if int(row['segments']) == 1 and row['matched'] >= 5:
                    row.update(error_metrics(data, common if intact else []))
                    row.update(relative_motion(tum, reference))
                yield row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs', type=Path)
    p.add_argument('euroc', type=Path, help='parent of the six sequence directories')
    p.add_argument('csv', type=Path)
    args = p.parse_args()
    rows = list(score(args.runs, args.euroc, json.loads(LOCK.read_text())))
    columns = ['sequence', 'case', 'version', 'order', 'frames', 'matched', 'common_matches',
               *METRICS, *RUN_FIELDS]
    with args.csv.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, columns, lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(float(v), 7) if isinstance(v, (float, np.floating)) else v
                             for k, v in row.items()})


if __name__ == '__main__':
    main()
