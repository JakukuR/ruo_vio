#!/usr/bin/env python3
"""Convert ROS 1 .bag (or ROS 2 bag) stereo+IMU dataset to EuRoC ASL format + r680_vio YAML."""
import argparse
import csv
from pathlib import Path
import numpy as np
import yaml
from rosbags.highlevel import AnyReader


def quat_to_rot(qx, qy, qz, qw):
    n = np.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ], dtype=np.float64)


def make_tf(t, q):
    m = np.eye(4, dtype=np.float64)
    m[:3, :3] = quat_to_rot(*q)
    m[:3, 3] = t
    return m


def resolve_tf(edges, parent, child):
    """BFS over static TF graph to compute T_{parent, child}."""
    if parent == child:
        return np.eye(4, dtype=np.float64)
    adj = {}
    for (p, c), m in edges.items():
        adj.setdefault(p, []).append((c, m))
        adj.setdefault(c, []).append((p, np.linalg.inv(m)))
    queue = [(parent, np.eye(4, dtype=np.float64))]
    visited = {parent}
    while queue:
        cur, m_cur = queue.pop(0)
        if cur == child:
            return m_cur
        for nxt, m_step in adj.get(cur, []):
            if nxt not in visited:
                visited.add(nxt)
                queue.append((nxt, m_cur @ m_step))
    raise RuntimeError(f'Cannot find TF path from {parent} to {child}; frames={sorted(adj.keys())}')


def write_pgm(path: Path, arr: np.ndarray):
    h, w = arr.shape[:2]
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    with path.open('wb') as f:
        f.write(f'P5\n{w} {h}\n255\n'.encode('ascii'))
        f.write(np.ascontiguousarray(arr, dtype=np.uint8).tobytes())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('bag_path', type=Path)
    parser.add_argument('out_dir', type=Path)
    parser.add_argument('--inspect', action='store_true')
    parser.add_argument('--left-topic', default='')
    parser.add_argument('--right-topic', default='')
    parser.add_argument('--left-info', default='')
    parser.add_argument('--right-info', default='')
    parser.add_argument('--imu-topic', default='')
    parser.add_argument('--max-frames', type=int, default=0)
    args = parser.parse_args()

    with AnyReader([args.bag_path]) as reader:
        if args.inspect:
            for c in reader.connections:
                print(f'{c.topic:50s} {c.msgtype:40s} count={c.msgcount}')
            return

        # Auto-detect topics if omitted.
        topics = {c.topic: c for c in reader.connections}
        def pick(hint, mtypes, substrs):
            if hint:
                return hint
            for t, c in topics.items():
                if any(m in c.msgtype for m in mtypes) and all(s in t.lower() for s in substrs):
                    return t
            raise RuntimeError(f'Could not auto-detect topic matching {mtypes} {substrs}')

        left_t = pick(args.left_topic, ('Image',), ('left',))
        right_t = pick(args.right_topic, ('Image',), ('right',))
        left_info_t = pick(args.left_info, ('CameraInfo',), ('left',))
        right_info_t = pick(args.right_info, ('CameraInfo',), ('right',))
        imu_t = pick(args.imu_topic, ('Imu',), ('imu',))
        tf_topics = [t for t, c in topics.items() if 'TFMessage' in c.msgtype]

        print(f'Using left={left_t} right={right_t} imu={imu_t} tf={tf_topics}')

        mav0 = args.out_dir / 'mav0'
        (mav0 / 'cam0' / 'data').mkdir(parents=True, exist_ok=True)
        (mav0 / 'cam1' / 'data').mkdir(parents=True, exist_ok=True)
        (mav0 / 'imu0').mkdir(parents=True, exist_ok=True)

        tf_edges = {}
        cam_info = {}
        imu_frame = None
        left_frame = None
        right_frame = None

        imu_rows = []
        cam0_rows = []
        cam1_rows = []

        selected_topics = {left_t, right_t, left_info_t, right_info_t, imu_t} | set(tf_topics)
        conns = [c for c in reader.connections if c.topic in selected_topics]

        for conn, bag_ts, rawdata in reader.messages(connections=conns):
            msg = reader.deserialize(rawdata, conn.msgtype)
            if conn.topic in tf_topics:
                for tr in msg.transforms:
                    p = tr.header.frame_id.lstrip('/')
                    c = tr.child_frame_id.lstrip('/')
                    t = (tr.transform.translation.x, tr.transform.translation.y, tr.transform.translation.z)
                    q = (tr.transform.rotation.x, tr.transform.rotation.y, tr.transform.rotation.z, tr.transform.rotation.w)
                    tf_edges[(p, c)] = make_tf(t, q)
            elif conn.topic == left_info_t and 'left' not in cam_info:
                cam_info['left'] = msg
                left_frame = msg.header.frame_id.lstrip('/')
            elif conn.topic == right_info_t and 'right' not in cam_info:
                cam_info['right'] = msg
                right_frame = msg.header.frame_id.lstrip('/')
            elif conn.topic == imu_t:
                if imu_frame is None:
                    imu_frame = msg.header.frame_id.lstrip('/')
                ts_ns = int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)
                w = msg.angular_velocity
                a = msg.linear_acceleration
                imu_rows.append((ts_ns, w.x, w.y, w.z, a.x, a.y, a.z))
            elif conn.topic in (left_t, right_t):
                is_left = conn.topic == left_t
                if args.max_frames > 0:
                    if is_left and len(cam0_rows) >= args.max_frames:
                        continue
                    if not is_left and len(cam1_rows) >= args.max_frames:
                        continue
                ts_ns = int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)
                if is_left and left_frame is None:
                    left_frame = msg.header.frame_id.lstrip('/')
                if not is_left and right_frame is None:
                    right_frame = msg.header.frame_id.lstrip('/')

                if 'CompressedImage' in conn.msgtype:
                    ext = '.jpg' if 'jpeg' in msg.format.lower() or 'jpg' in msg.format.lower() else '.png'
                    fname = f'{ts_ns}{ext}'
                    out_img = mav0 / ('cam0' if is_left else 'cam1') / 'data' / fname
                    out_img.write_bytes(bytes(msg.data))
                else:
                    fname = f'{ts_ns}.pgm'
                    out_img = mav0 / ('cam0' if is_left else 'cam1') / 'data' / fname
                    data = np.frombuffer(msg.data, dtype=np.uint8)
                    bpp = len(data) // (msg.height * msg.width)
                    arr = data.reshape((msg.height, msg.width, bpp)) if bpp > 1 else data.reshape((msg.height, msg.width))
                    write_pgm(out_img, arr)

                if is_left:
                    cam0_rows.append((ts_ns, fname))
                else:
                    cam1_rows.append((ts_ns, fname))

        # Write ASL CSVs.
        with (mav0 / 'imu0' / 'data.csv').open('w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['#timestamp [ns]', 'w_RS_S_x', 'w_RS_S_y', 'w_RS_S_z', 'a_RS_S_x', 'a_RS_S_y', 'a_RS_S_z'])
            for row in sorted(imu_rows):
                w.writerow(row)
        for name, rows in (('cam0', cam0_rows), ('cam1', cam1_rows)):
            with (mav0 / name / 'data.csv').open('w', newline='') as f:
                w = csv.writer(f)
                w.writerow(['#timestamp [ns]', 'filename'])
                for row in sorted(rows):
                    w.writerow(row)

        # Build r680_vio YAML config from CameraInfo + tf_static.
        t_b_c0 = resolve_tf(tf_edges, imu_frame, left_frame)
        t_b_c1 = resolve_tf(tf_edges, imu_frame, right_frame)
        is_rectified = 'image_rect' in left_t.lower()

        def cam_dict(ci, rectified):
            if rectified:
                p = list(ci.p) if hasattr(ci, 'p') else list(ci.P)
                return dict(model='pinhole_radtan', width=int(ci.width), height=int(ci.height),
                            fx=float(p[0]), fy=float(p[5]), cx=float(p[2]), cy=float(p[6]),
                            distortion=[0.0, 0.0, 0.0, 0.0])
            model = ci.distortion_model.lower()
            if 'equidistant' in model or 'fisheye' in model:
                m_out = 'kannala_brandt4'
            else:
                m_out = 'pinhole_radtan'
            k = list(ci.k) if hasattr(ci, 'k') else list(ci.K)
            d = [float(x) for x in (ci.d if hasattr(ci, 'd') else ci.D)]
            return dict(model=m_out, width=int(ci.width), height=int(ci.height),
                        fx=float(k[0]), fy=float(k[4]), cx=float(k[2]), cy=float(k[5]),
                        distortion=d)

        if is_rectified:
            ci_l = cam_info['left']
            ci_r = cam_info['right']
            r_rect = np.array(list(ci_l.r) if hasattr(ci_l, 'r') else list(ci_l.R), dtype=np.float64).reshape(3, 3)
            t_rot = np.eye(4, dtype=np.float64)
            t_rot[:3, :3] = r_rect.T
            t_b_c0 = t_b_c0 @ t_rot
            p_r = list(ci_r.p) if hasattr(ci_r, 'p') else list(ci_r.P)
            baseline = -float(p_r[3]) / float(p_r[0]) if abs(float(p_r[0])) > 1e-6 else np.linalg.norm(t_b_c1[:3, 3] - t_b_c0[:3, 3])
            t_shift = np.eye(4, dtype=np.float64)
            t_shift[0, 3] = baseline
            t_b_c1 = t_b_c0 @ t_shift
            print(f'Rectified stereo detected: baseline={baseline:.5f} m')

        print(f'Resolved TF: {imu_frame} -> {left_frame} (t={t_b_c0[:3,3].round(4)}), '
              f'{imu_frame} -> {right_frame} (t={t_b_c1[:3,3].round(4)})')

        cfg = dict(
            rig=dict(
                cam_imu_time_offset_s=0.0,
                left=cam_dict(cam_info['left'], is_rectified),
                right=cam_dict(cam_info['right'], is_rectified),
                t_b_c0=[float(x) for x in t_b_c0.reshape(-1)],
                t_b_c1=[float(x) for x in t_b_c1.reshape(-1)],
            ),
            imu=dict(gyro_noise_density=0.001, accel_noise_density=0.01,
                     gyro_random_walk=0.0001, accel_random_walk=0.001, nominal_rate_hz=100.0),
            frontend=dict(pyramid_levels=4, patch_half_size=2, max_iterations=10,
                          fb_threshold_px=1.0, stereo_epipolar_px=3.0, grid_cols=10, grid_rows=6,
                          max_features=140, fast_threshold=16, min_feature_dist_px=20),
            edge_aligner=dict(mode='adaptive', pyramid_levels=3, adaptive_edge_threshold=True,
                              max_dt_px=20.0, cauchy_scale_px=2.0, max_stereo_edge_points=320,
                              illum_jump_ratio=0.18),
            backend=dict(use_imu=True, enable_zupt=True, enable_wheel_prior=False, window_size=7,
                         max_gn_iterations=5, huber_delta_px=2.5, pixel_noise_sigma=1.5,
                         min_parallax_px=12.0),
            guard=dict(max_gyro_bias_radps=0.5, max_accel_bias_mps2=4.0,
                       max_step_translation_m=2.5, max_step_rotation_rad=1.5, min_visual_features=10),
        )
        cfg_path = args.out_dir / 'vio_config.yaml'
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        print(f'Exported {len(cam0_rows)} left, {len(cam1_rows)} right, {len(imu_rows)} IMU -> {mav0}')
        print(f'Generated config -> {cfg_path}')


if __name__ == '__main__':
    main()
