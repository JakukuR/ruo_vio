#!/usr/bin/env python3
"""Generate an r680_vio YAML config from a TUM-VI Kalibr camchain.yaml."""
import argparse
from pathlib import Path
import numpy as np
import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('camchain_yaml', type=Path, help='Path to TUM-VI dso/camchain.yaml')
    ap.add_argument('out_yaml', type=Path, help='Output r680_vio YAML path')
    args = ap.parse_args()

    cc = yaml.safe_load(args.camchain_yaml.read_text())
    c0 = cc['cam0']
    c1 = cc['cam1']

    def cam_entry(c):
        fx, fy, cx, cy = [float(x) for x in c['intrinsics']]
        w, h = [int(x) for x in c['resolution']]
        dist = [float(x) for x in c['distortion_coeffs']]
        dm = str(c.get('distortion_model', 'equidistant'))
        model = 'kannala_brandt4' if dm == 'equidistant' else 'pinhole_radtan'
        return dict(model=model, width=w, height=h, fx=fx, fy=fy, cx=cx, cy=cy, distortion=dist)

    # Kalibr T_cam_imu maps IMU -> cam; r680_vio expects t_b_c = T_imu_cam = inv(T_cam_imu).
    t_c0_b = np.array(c0['T_cam_imu'], dtype=np.float64)
    t_c1_b = np.array(c1['T_cam_imu'], dtype=np.float64)
    t_b_c0 = np.linalg.inv(t_c0_b)
    t_b_c1 = np.linalg.inv(t_c1_b)
    ts_offset = float(c0.get('timeshift_cam_imu', 0.0))

    cfg = dict(
        rig=dict(
            cam_imu_time_offset_s=ts_offset,
            left=cam_entry(c0),
            right=cam_entry(c1),
            t_b_c0=[float(x) for x in t_b_c0.reshape(-1)],
            t_b_c1=[float(x) for x in t_b_c1.reshape(-1)],
        ),
        imu=dict(
            gyro_noise_density=0.00016,
            accel_noise_density=0.0028,
            gyro_random_walk=2.2e-5,
            accel_random_walk=8.6e-4,
            nominal_rate_hz=200.0,
        ),
        frontend=dict(
            pyramid_levels=4,
            patch_half_size=2,
            max_iterations=10,
            fb_threshold_px=0.8,
            stereo_epipolar_px=2.5,
            grid_cols=10,
            grid_rows=10,
            max_features=150,
            fast_threshold=16,
            min_feature_dist_px=18,
            enable_hybrid_frontend=True,
            hybrid_low_track_threshold=35,
        ),
        edge_aligner=dict(
            mode='adaptive',
            pyramid_levels=3,
            adaptive_edge_threshold=True,
            max_dt_px=20.0,
            cauchy_scale_px=2.0,
            max_stereo_edge_points=320,
            illum_jump_ratio=0.18,
        ),
        backend=dict(
            use_imu=True,
            enable_zupt=True,
            enable_wheel_prior=False,
            window_size=7,
            max_gn_iterations=5,
            huber_delta_px=2.0,
            pixel_noise_sigma=1.2,
            min_parallax_px=10.0,
        ),
        guard=dict(
            max_gyro_bias_radps=0.3,
            max_accel_bias_mps2=2.5,
            max_step_translation_m=1.5,
            max_step_rotation_rad=1.2,
            min_visual_features=10,
        ),
        loop_closure=dict(
            enabled=True,
            min_query_interval_s=0.45,
            min_frame_gap=35,
            min_global_similarity=0.42,
            min_local_matches=22,
            min_pnp_inliers=18,
            max_gravity_tilt_diff_rad=0.25,
        ),
    )
    args.out_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f'Generated TUM-VI config -> {args.out_yaml}')


if __name__ == '__main__':
    main()
