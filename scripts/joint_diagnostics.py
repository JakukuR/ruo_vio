"""Aggregate the conditional NEES and natural-image translation diagnostics."""
from pathlib import Path
import argparse
import csv
from itertools import groupby
import numpy as np


def groups(file, keys):
    with file.open() as f:
        rows = list(csv.DictReader(f))
    def key(row):
        return tuple(int(row[col]) for col in keys)
    for k, g in groupby(sorted(rows, key=key), key):
        yield dict(zip(keys, k)), list(g)


def nees(file):
    for group, rows in groups(file, ('combined_prior', 'anisotropic', 'bearing', 'known_cov')):
        if len(set(r['seed'] for r in rows)) != 256 or len(rows) != 256:
            raise ValueError('Incomplete Monte Carlo results')
        e, n, c = np.array([[float(r[k]) for k in ('error_mm', 'nees3', 'covered95')]
                            for r in rows]).T
        yield dict(group, trials=len(rows), rmse_mm=np.sqrt(np.mean(e ** 2)),
                   mean_nees3=np.mean(n), coverage95=np.mean(c))


def patches(file):
    for group, rows in groups(file, ('noise',)):
        trials = {(r['sequence'], r['index']): (int(r['original']), int(r['tracked'])) for r in rows}
        total, tracked = np.sum(list(trials.values()), axis=0)
        if len(trials) != 80 or tracked != len(rows):
            raise ValueError('Incomplete tracking results')
        e, weak, strong, variance, scalar = np.array([
            [float(r[k]) for k in ('err2', 'weak2', 'strong2', 'variance', 'scalar_var')]
            for r in rows]).T
        low, _, _, high = np.array_split(np.argsort(variance), 4)
        yield dict(group, pairs=len(trials), detected=total, retained=tracked,
                   rmse_px=np.sqrt(np.mean(e)), weak_px=np.sqrt(np.mean(weak)),
                   strong_px=np.sqrt(np.mean(strong)), low_q_px=np.sqrt(np.mean(e[low])),
                   high_q_px=np.sqrt(np.mean(e[high])), avg_trace_px2=np.mean(variance),
                   avg_scalar_var_px2=np.mean(scalar))


def write(out, rows):
    rows = list(rows)
    with out.open('w', newline='') as stream:
        w = csv.DictWriter(stream, list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mc', type=Path)
    p.add_argument('patches', type=Path)
    p.add_argument('out', type=Path)
    a = p.parse_args()
    write(a.out / 'joint-nees.csv', nees(a.mc))
    write(a.out / 'joint-patches.csv', patches(a.patches))
