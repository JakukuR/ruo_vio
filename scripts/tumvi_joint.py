#!/usr/bin/env python3
"""Transfer the two locked binaries to calibrated TUM VI room1 and room2."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import zipfile

import numpy as np
import yaml

from euroc_joint import PROTOCOL, ROOT
from replay_frozen_euroc import digest, replay, verify
from score_frozen_euroc import score, METRICS, RUN_FIELDS

TUM_LOCK = PROTOCOL.with_name('tumvi-joint-lock.json')
CALIB_SHA = '75a86682894465e1bdf17d922517c559cba5b516599bca5387146a4bf6a97135'


def prepare(folder, source, calib):
    if digest(calib) != CALIB_SHA:
        raise ValueError('Unexpected TUM VI calibration archive')
    old = json.loads(PROTOCOL.read_text())
    verify(old, source)
    with zipfile.ZipFile(calib) as z:
        cameras = yaml.safe_load(z.read('pinhole-equi-512/camchain-imucam-imucalib.yaml'))
        imu = yaml.safe_load(z.read('pinhole-equi-512/imu-imucalib.yaml'))['imu0']
    rig = {'cam_imu_time_offset_s': imu['time_offset']}
    for i, name in enumerate(['left', 'right']):
        c = cameras[f'cam{i}']
        assert c['distortion_model'] == 'equidistant'
        fx, fy, cx, cy = c['intrinsics']
        width, height = c['resolution']
        rig[name] = dict(model='equidistant', width=width, height=height, fx=fx, fy=fy,
                         cx=cx, cy=cy, distortion=c['distortion_coeffs'])
        rig[f't_b_c{i}'] = np.linalg.inv(c['T_cam_imu']).ravel().tolist()
    prefix = yaml.safe_dump({'rig': rig}, sort_keys=False, default_flow_style=None)
    prefix += 'imu:\n'
    for dst, src in [('gyro', 'gyroscope'), ('accel', 'accelerometer')]:
        for field in ('noise_density', 'random_walk'):
            prefix += f"  {dst}_{field}: {imu[src + '_' + field]}\n"
    prefix += f"  nominal_rate_hz: {imu['update_rate']}\n"
    folder.mkdir(exist_ok=False, parents=True)
    lock = dict(model_sha256=old['model_sha256'], seed=old['seed'], inputs={}, cases={'normal': []},
                calibration_sha256=CALIB_SHA, script_sha256=digest(Path(__file__)),
                sequence_order={'dataset-room1_512_16': ['original', 'joint'],
                                'dataset-room2_512_16': ['joint', 'original']})
    shutil.copy2(source / 'hfnet-local.onnx', folder)
    for label in ('original', 'joint'):
        spec = old['inputs'][label]
        shutil.copy2(source / label, folder)
        text = (source / Path(spec['configuration']).name).read_text()
        cfg = folder / f'tumvi_{label}.yaml'
        cfg.write_text(prefix + text[text.index('  reject_impulses:'):])
        lock['inputs'][label] = dict(spec, configuration=cfg.name, configuration_sha256=digest(cfg))
    verify(lock, folder)
    return lock


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('workspace', type=Path)
    p.add_argument('--prepare', nargs=2, type=Path, metavar=('EUROC_LOCKED', 'CALIB_ZIP'))
    p.add_argument('--mav0', type=Path)
    p.add_argument('--score', nargs=2, type=Path, metavar=('REFERENCE_ROOT', 'OUTPUT_CSV'))
    a = p.parse_args()
    folder, runs = a.workspace / 'locked', a.workspace / 'runs'
    if a.prepare:
        fresh = prepare(folder, *a.prepare)
        if not TUM_LOCK.exists():
            TUM_LOCK.write_text(json.dumps(fresh, indent=2) + '\n')
        elif fresh != json.loads(TUM_LOCK.read_text()):
            raise ValueError('Prepared files differ from frozen inputs')
    lock = json.loads(TUM_LOCK.read_text())
    if digest(Path(__file__)) != lock['script_sha256']:
        raise ValueError('TUM VI script changed')
    for name, expected in json.loads(PROTOCOL.read_text())['scripts'].items():
        if digest(ROOT / 'scripts' / name) != expected:
            raise ValueError(name)
    if a.mav0:
        replay(lock, folder, a.mav0, runs, normal_cpus='4-7')
    if a.score:
        refs, output = a.score
        rows = list(score(runs, refs, lock))
        with output.open('w', newline='') as s:
            writer = csv.DictWriter(s, ['sequence', 'case', 'version', 'order', 'frames',
                                         'matched', 'common_matches', *METRICS, *RUN_FIELDS],
                                    lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
