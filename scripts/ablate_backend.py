"""Replay EuRoC with matched settings; optionally save a TRON trajectory without scoring it."""
import argparse
import concurrent.futures
import os
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
SEQUENCES = ('V1_01_easy', 'V1_02_medium', 'V1_03_difficult', 'MH_03_medium')
MODES = {'baseline': [], 'lm': ['--enable-lm'], 'depth': ['--inverse-depth'],
         'fej': ['--fej'], 'dt': ['--fej', '--dt-covariance'],
         'td0': ['--fej', '--dt-covariance', '--hold-td-at-nominal'],
         'all': ['--fej', '--dt-covariance', '--estimate-td']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--runner', type=Path, default=ROOT / 'build/r680_vio_euroc_runner')
    parser.add_argument('--modes', nargs='+', choices=MODES, default=[mode for mode in MODES if mode != 'td0'])
    parser.add_argument('--save-100hz', action='store_true',
                        help='also export IMU-propagated local odometry on a 100 Hz time grid')
    parser.add_argument('--save-tron', action='store_true')
    parser.add_argument('--hfnet-model', type=Path,
                        help='enable hybrid recovery and loop closure using the published HF-Net ORT model')
    parser.add_argument('--first-core', type=int, default=0,
                        help='first index in the allowed CPU list')
    args = parser.parse_args()
    if args.hfnet_model and not args.hfnet_model.is_file():
        parser.error('HF-Net model file is missing')
    args.output.mkdir(parents=True, exist_ok=True)
    cpus = sorted(os.sched_getaffinity(0))

    if args.first_core < 0:
        parser.error('--first-core must be nonnegative')
    cpus = cpus[args.first_core:]
    if not cpus:
        parser.error('no allowed CPU at the requested index')

    def run(mode, sequence, worker):
        prefix = args.output / f'{mode}-{sequence}'
        trajectory = prefix.with_suffix('.tum')
        data = ROOT / 'datasets' / sequence
        config = data / 'vio_config.yaml' if sequence == 'tron_asl' else ROOT / 'config/euroc_stereo_imu.yaml'
        cores = cpus[2*worker:2*worker+2] or cpus[:1]
        command = ['taskset', '-c', ','.join(map(str, cores)), args.runner.resolve(),
                   config, data / 'mav0', trajectory, '--edge-mode', 'adaptive', *MODES[mode]]
        if args.save_100hz:
            command.extend(['--out-imu-tum', prefix.with_suffix('.imu.tum')])
        if args.hfnet_model:
            map_trajectory = prefix.with_suffix('.map.tum')
            command.extend(['--enable-hybrid', '--enable-loop', '--hfnet-model',
                            args.hfnet_model.resolve(), '--out-loop-tum', map_trajectory])
        with prefix.with_suffix('.log').open('w') as log:
            subprocess.run(command, stdout=log, stderr=log, check=True)
            log.flush()
            if args.hfnet_model:
                summary = prefix.with_suffix('.log').read_text()
                if 'HF-Net inference backend: ONNX Runtime (published export)' not in summary:
                    raise RuntimeError(f'Published HF-Net ONNX Runtime backend unavailable for {prefix}')
                if not re.search(r'hfnet_inferences=[1-9]\d*, hfnet_failures=0,', summary):
                    raise RuntimeError(f'Real HF-Net inference was not verified for {prefix}')
                if not re.search(r'opt_kfs=[1-9]\d*,', summary) or not map_trajectory.is_file():
                    raise RuntimeError(f'No optimized keyframes for {prefix}')
            if sequence == 'tron_asl':
                return
            evaluator = [sys.executable, ROOT / 'scripts/eval_euroc_ate.py']
            truth = data / 'mav0/state_groundtruth_estimate0/data.csv'
            subprocess.run([*evaluator, trajectory, truth], stdout=log, check=True)
            extra_trajectories = []
            if args.hfnet_model:
                extra_trajectories.append(map_trajectory)
            if args.save_100hz:
                extra_trajectories.append(prefix.with_suffix('.imu.tum'))
            for extra in extra_trajectories:
                with extra.with_suffix('.log').open('w') as score:
                    subprocess.run([*evaluator, extra, truth], stdout=score, check=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for mode in args.modes:
            jobs = [pool.submit(run, mode, seq, idx) for idx, seq in enumerate(SEQUENCES)]
            for job in jobs:
                job.result()
    if args.save_tron:
        run(args.modes[-1], 'tron_asl', 0)


if __name__ == '__main__':
    main()
