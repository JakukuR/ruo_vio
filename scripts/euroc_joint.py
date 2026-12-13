#!/usr/bin/env python3
"""Freeze, run, or score the fixed EuRoC bearing/patch factorial experiment."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess

from replay_frozen_euroc import LOCK, digest, replay, verify
from score_frozen_euroc import score, verify_complete, METRICS, RUN_FIELDS

ROOT = LOCK.parents[1]
PROTOCOL = LOCK.with_name('euroc-joint-lock.json')
DEV = ['V1_01_easy', 'V1_03_difficult', 'MH_05_difficult', 'V2_02_medium', 'V2_03_difficult']


def freeze(original_dir, candidate, folder, path):
    previous = json.loads(LOCK.read_text())
    folder.mkdir(parents=True, exist_ok=False)
    for name in ['original', 'hfnet-local.onnx', 'euroc_hf_direct.yaml']:
        shutil.copy2(original_dir / name, folder / name)
    base = (folder / 'euroc_hf_direct.yaml').read_text()
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    inputs = {'original': previous['inputs']['original']}
    for label in ['bearing', 'patch', 'joint']:
        spec = base
        if label != 'patch':
            spec = spec.replace('  inverse_depth: true', '  inverse_depth: true\n  optimize_host_bearing: true')
        if label != 'bearing':
            spec = spec.replace('  mode: hf_direct', '  mode: hf_direct\n  patch_covariance: true')
        cfg = folder / f'euroc_hf_direct_{label}.yaml'
        cfg.write_text(spec)
        if label == 'joint' and spec != (ROOT / 'config' / cfg.name).read_text():
            raise ValueError('Joint profile contains additional changes')
        shutil.copy2(candidate, folder / label)
        inputs[label] = dict(commit=commit, runner_sha256=digest(folder / label),
                             configuration=cfg.name, configuration_sha256=digest(cfg))
    sequences = list(previous['sequence_order']) + DEV
    lock = dict(seed=previous['seed'], model_sha256=previous['model_sha256'], inputs=inputs,
                cases=previous['cases'], development=DEV, sequence_order={},
                scripts={p: digest(ROOT / 'scripts' / p) for p in
                         ['euroc_joint.py', 'replay_frozen_euroc.py', 'score_frozen_euroc.py',
                          'benchmark_hf_direct.py', 'eval_euroc_ate.py']})
    for i, seq in enumerate(sequences):
        labels = ['original', 'joint', 'bearing', 'patch']
        lock['sequence_order'][seq] = labels[::-1] if i % 2 else labels
    verify(lock, folder)
    with path.open('x') as stream:
        json.dump(lock, stream, indent=2)
        stream.write('\n')


def subset(lock, sequences, cases, labels):
    return dict(lock, inputs={k: lock['inputs'][k] for k in labels},
                cases={c: lock['cases'][c] for c in cases},
                sequence_order={s: [k for k in lock['sequence_order'][s] if k in labels]
                                for s in sequences})


def run(lock, folder, out, mav0):
    verify(lock, folder)
    seq = mav0.parent.name
    # Primary arms use identical P-core pairs, swapped between sequences.
    order = lock['sequence_order'][seq]
    arms = [k for k in order if k in ('original', 'joint')]
    ablations = [k for k in order if k not in arms]
    jobs = [(k, 'normal', cpu) for k, cpu in zip(arms + ablations, ['0-3', '8-11', '4-5', '6-7'])]
    for case, cpus in [('light', ['12-13', '14-15']), ('blackout', ['16-17', '18-19'])]:
        jobs.extend((k, case, cpu) for k, cpu in zip(arms, cpus))
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = [pool.submit(replay, subset(lock, [seq], [case], [k]),
                               folder, mav0, out, cpus, cpus) for k, case, cpus in jobs]
        for f in futures:
            f.result()


def evaluate(lock, runs, refs, output):
    groups = [subset(lock, lock['sequence_order'], ['normal'], lock['inputs']),
              subset(lock, lock['sequence_order'], ['light', 'blackout'], ['original', 'joint'])]
    for group in groups:
        verify_complete(runs, group)
    fields = ['sequence', 'case', 'version', 'order', 'frames', 'matched', 'common_matches',
              *METRICS, *RUN_FIELDS]
    rows = [r for group in groups for r in score(runs, refs, group)]
    with output.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fields, lineterminator='\n')
        writer.writeheader()
        for row in rows:
            row['order'] = ''  # concurrent, not sequential
            writer.writerow(row)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lock', type=Path, default=PROTOCOL)
    cmds = p.add_subparsers(dest='action', required=True)
    for action, paths in [('freeze', ['original_dir', 'candidate', 'folder']),
                          ('run', ['folder', 'runs', 'mav0']), ('score', ['runs', 'refs', 'csv'])]:
        parser = cmds.add_parser(action)
        for name in paths:
            parser.add_argument(name, type=Path)
    a = p.parse_args()
    if a.action == 'freeze':
        freeze(a.original_dir, a.candidate, a.folder, a.lock)
        return
    lock = json.loads(a.lock.read_text())
    for name, expected in lock['scripts'].items():
        if digest(ROOT / 'scripts' / name) != expected:
            raise ValueError(f'Script changed after freeze: {name}')
    if a.action == 'run':
        run(lock, a.folder, a.runs, a.mav0)
    else:
        evaluate(lock, a.runs, a.refs, a.csv)


if __name__ == '__main__':
    main()
