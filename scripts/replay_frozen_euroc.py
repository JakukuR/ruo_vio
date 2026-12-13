#!/usr/bin/env python3
"""Run the locked EuRoC profiles without reading ground truth or scoring any poses."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile
import time

LOCK = Path(__file__).resolve().parents[1] / 'docs/euroc-blind-lock.json'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify(lock, folder):
    files = {'hfnet-local.onnx': lock['model_sha256']}
    for label, spec in lock['inputs'].items():
        files[label] = spec['runner_sha256']
        files[Path(spec['configuration']).name] = spec['configuration_sha256']
    for name, expected in files.items():
        if digest(folder / name) != expected:
            raise ValueError(f'Frozen input mismatch: {name}')


def replay(lock, folder, mav0, out, normal_cpus='0-3', stress_cpus='0-19'):
    verify(lock, folder)
    sequence = mav0.parent.name
    order = lock['sequence_order'][sequence]
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        # The runner sees only sensor streams, including when used on a full dataset.
        sensors = Path(tmp)
        for stream in ('imu0', 'cam0', 'cam1'):
            (sensors / stream).symlink_to((mav0 / stream).resolve(strict=True))

        def run(label, case):
            suffix = f'{sequence}-{case}-{label}'
            prefix = out / suffix
            log, tum = prefix.with_suffix('.log'), prefix.with_suffix('.tum')
            metadata = prefix.with_suffix('.json')
            cpus = normal_cpus if case == 'normal' else stress_cpus
            cfg = Path(lock['inputs'][label]['configuration']).name
            flags = ['--rng-seed', str(lock['seed']), '--hfnet-model',
                     folder / 'hfnet-local.onnx', *lock['cases'][case]]
            command = ['taskset', '-c', cpus, folder / label, folder / cfg, sensors, tum, *flags]
            if metadata.exists():
                record = json.loads(metadata.read_text())
                if (record['log_sha256'] != digest(log) or record['tum_sha256'] != digest(tum)
                        or record['runner_sha256'] != digest(folder / label)):
                    raise ValueError(f'Invalid previous output: {suffix}')
                return
            if tum.exists() or log.exists():
                raise FileExistsError(f'Inspect interrupted run before continuing: {suffix}')
            start = time.time_ns()
            with log.open('x') as stream:
                result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
            end = time.time_ns()
            result.check_returncode()
            if not any(line.startswith('Processed ') for line in log.read_text().splitlines()):
                raise RuntimeError(f'No run summary: {suffix}')
            record = dict(sequence=sequence, case=case, version=label, cpus=cpus,
                          start_ns=start, end_ns=end, log_sha256=digest(log),
                          tum_sha256=digest(tum), runner_sha256=digest(folder / label))
            metadata.write_text(json.dumps(record, indent=2) + '\n')
            print(time.strftime('%T'), 'completed', suffix, flush=True)

        if 'normal' in lock['cases']:
            for label in order:
                run(label, 'normal')
        with ThreadPoolExecutor(max_workers=6) as pool:
            jobs = [pool.submit(run, label, case) for case in lock['cases']
                    if case != 'normal' for label in order]
            for job in jobs:
                job.result()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, help='locked executables, configs and hfnet-local.onnx')
    parser.add_argument('out', type=Path)
    parser.add_argument('mav0', nargs='+', type=Path)
    parser.add_argument('--normal-cpus', default='0-3')
    parser.add_argument('--stress-cpus', default='0-19')
    args = parser.parse_args()
    manifest = json.loads(LOCK.read_text())
    for path in args.mav0:
        replay(manifest, args.folder, path, args.out, args.normal_cpus, args.stress_cpus)
