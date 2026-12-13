#!/usr/bin/env python3
"""Summarize paired replay results without imputing failed trajectories."""
import argparse
import csv
from pathlib import Path
import json
from statistics import mean, median
from euroc_joint import PROTOCOL
from joint_diagnostics import write

LABELS = ('original', 'bearing', 'patch', 'joint')


def summary(rows):
    names = {r['sequence'] for r in rows}
    if len(names) != len(rows):
        raise ValueError('Duplicate sequence')
    result = dict(sequences=len(names))
    for k in ['frames', 'valid', 'lost', 'recoveries', 'reloc_successes', 'inertial_restarts',
              'hfnet_failures', 'imu_timing_resets', 'matched']:
        result[k] = sum(int(r[k]) for r in rows)
    result['fragmented'] = sum(int(r['segments']) != 1 for r in rows)
    if result['recoveries']:
        result['recovery_s'] = sum(float(r['mean_recovery_s']) * int(r['recoveries'])
                                   for r in rows) / result['recoveries']
    else:
        result['recovery_s'] = ''
    for name in ['ate_cm', 'common_ate_cm', 'xy_cm', 'z_cm', 'xy_drift30_cm', 'chord10_cm',
                 'rpe_rmse_mm', 'rotation_rmse_deg', 'avg_frame_ms', 'avg_frontend_ms',
                 'avg_backend_ms', 'frame_p99_ms']:
        result[name] = mean(float(r[name]) for r in rows) if all(r[name] for r in rows) else ''
    result['median_cm'] = median(float(r['ate_cm']) for r in rows) if result['ate_cm'] != '' else ''
    result['worst_p99_ms'] = max(float(r['frame_p99_ms']) for r in rows)
    return result


def compare(rows, lock):
    sequences = set(lock['sequence_order'])
    dev = set(lock['development'])
    sets = {'all': sequences, 'dev5': dev, 'previous6': sequences - dev}
    for site in ['MH', 'V1', 'V2']:
        sets[site] = {s for s in sequences if s.startswith(site)}
    for case in lock['cases']:
        for group, seqs in sets.items():
            base = {r['sequence']: r for r in rows if r['case'] == case and
                    r['version'] == 'original' and r['sequence'] in seqs}
            for label in LABELS if case == 'normal' else ('original', 'joint'):
                subset = [r for r in rows if r['case'] == case and r['version'] == label
                          and r['sequence'] in seqs]
                if set(base) != seqs or len(subset) != len(seqs):
                    raise ValueError('Incomplete group')
                info = summary(subset)
                d = [float(r['ate_cm']) - float(base[r['sequence']]['ate_cm']) for r in subset
                     if r['ate_cm'] and base[r['sequence']]['ate_cm']]
                complete = len(d) == len(seqs)
                loo = [(sum(d) - x) / (len(d) - 1) for x in d] if complete and len(d) > 1 else []
                yield dict(case=case, group=group, version=label, **info,
                           paired_delta_cm=mean(d) if complete else '',
                           improved=sum(x < 0 for x in d) if complete else '',
                           omit_one_min_cm=min(loo) if loo else '',
                           omit_one_max_cm=max(loo) if loo else '')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('metrics', type=Path)
    parser.add_argument('summary', type=Path)
    args = parser.parse_args()
    with args.metrics.open() as f:
        records = list(csv.DictReader(f))
    if len(records) != 88:
        raise ValueError('Expected 88 replays')
    write(args.summary, compare(records, json.loads(PROTOCOL.read_text())))
