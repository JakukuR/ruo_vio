"""Convert a complete TideConfigurator raw-time recording and its Kalibr rig to r680 ASL.

Expose tide_configurator/calibration on PYTHONPATH. Both eyes use the hardware-paired
left VI timestamp used by the calibrator. PushImu applies the cam0 time shift.
"""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import yaml
from tide_calibration import recording, schurvins


def read_yaml(path):
    return yaml.safe_load(path.read_text())


def prepare(source, calibration, output, rotate_right):
    meta, _ = recording.metadata(source)
    domain = read_yaml(source / 'imu-source.yaml')
    if domain.get('intrinsics_applied') is not False or domain.get('imu_value_domain') != 'raw_si':
        raise ValueError('Expected uncorrected SC7U22 raw SI samples')
    if 'no time offset applied' not in meta.get('camera_timestamp', ''):
        raise ValueError('Expected unshifted VI timestamps')
    chain = read_yaml(calibration)
    imu = read_yaml(calibration.with_name('dataset-imu.yaml'))
    converted, shifts = schurvins.convert(chain, imu)
    params = converted['imu_params']
    rig = {'cam_imu_time_offset_s': float(shifts[0])}
    for index, side in enumerate(('left', 'right')):
        cam = chain[f'cam{index}']
        width, height = cam['resolution']
        if [width, height] != [meta['width'], meta['height']]:
            raise ValueError(f'{side} capture dimensions differ from calibration')
        fx, fy, cx, cy = cam['intrinsics']
        rig[side] = dict(model={'equidistant': 'kannala_brandt4', 'radtan': 'pinhole_radtan'}[cam['distortion_model']],
                         width=width, height=height, fx=fx, fy=fy, cx=cx, cy=cy,
                         distortion=cam['distortion_coeffs'])
        rig[f't_b_c{index}'] = converted['cameras'][index]['T_B_C']['data']
    if rotate_right:
        right = rig['right']
        if right['model'] != 'kannala_brandt4':
            raise ValueError('Right-eye half-turn supported here for equidistant calibration')
        right['cx'] = right['width'] - 1 - right['cx']
        right['cy'] = right['height'] - 1 - right['cy']
        orientation = np.diag([-1., -1., 1., 1.])
        t_b_c1 = np.reshape(rig['t_b_c1'], (4, 4)) @ orientation
        rig['t_b_c1'] = t_b_c1.ravel().tolist()
    cfg = read_yaml(Path(__file__).resolve().parents[1] / 'config/euroc_stereo_imu.yaml')
    cfg['rig'] = rig
    cfg['imu'] = dict(gyro_noise_density=params['sigma_omega_c'], accel_noise_density=params['sigma_acc_c'],
                      gyro_random_walk=params['sigma_omega_bias_c'], accel_random_walk=params['sigma_acc_bias_c'],
                      nominal_rate_hz=imu['imu0']['update_rate'])
    (output / 'vio_config.yaml').write_text('# Inputs: raw VI time and intrinsically corrected IMU SI.\n' +
                                            yaml.safe_dump(cfg, sort_keys=False))
    validator = recording.Validator(meta)
    cams = [output / 'mav0' / f'cam{i}' for i in range(2)]
    for cam in cams:
        (cam / 'data').mkdir(parents=True)
    with (cams[0] / 'data.csv').open('w') as left, (cams[1] / 'data.csv').open('w') as right:
        for stream in (left, right):
            stream.write('#timestamp [ns],filename\n')
        for header, lraw, rraw in recording.frames(source):
            validator.camera(header)
            timestamp = header[5]
            filename = f'{timestamp}.png'
            for cam, raw, stream in zip(cams, (lraw, rraw), (left, right)):
                frame = np.frombuffer(raw, dtype=np.uint8).reshape(header[3], header[2])
                if rotate_right and cam == cams[1]:
                    frame = cv2.rotate(frame, cv2.ROTATE_180)
                if not cv2.imwrite(str(cam / 'data' / filename), frame):
                    raise OSError(f'Could not write {cam}/{filename}')
                stream.write(f'{timestamp},{filename}\n')
    inertial = output / 'mav0/imu0'
    inertial.mkdir()
    accel, gyro, cross = (np.array(params[k]) for k in
                          ('accel_inverse_matrix', 'gyro_inverse_matrix', 'gyro_accel_matrix'))
    with (inertial / 'data.csv').open('w') as stream:
        writer = csv.writer(stream)
        writer.writerow(['#timestamp [ns]', 'gx', 'gy', 'gz', 'ax', 'ay', 'az'])
        for t, values in recording.imu_rows(source):
            validator.imu(t)
            a = accel @ values[3:]
            w = gyro @ values[:3] + cross @ a
            writer.writerow([t, *w, *a])
    return validator.finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('capture', 'camchain', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--rotate-right', action='store_true',
                        help='rotate right image and camera coordinates together for inverted equidistant rigs')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output directory')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as staging:
        result = Path(staging) / 'dataset'
        result.mkdir()
        report = prepare(args.capture, args.camchain, result, args.rotate_right)
        result.rename(args.output)
        print(report)


if __name__ == '__main__':
    main()
