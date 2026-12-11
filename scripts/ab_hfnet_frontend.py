#!/usr/bin/env python3
"""Fair A/B benchmark suite comparing KLT vs HF-Net primary visual frontends.

Backend code and parameters are held 100% identical across frontend modes in each scenario.
"""
import argparse
import concurrent.futures
import csv
import json
import math
from pathlib import Path
import re
import subprocess
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_tum_full(path: Path):
    ts, pos, quats = [], [], []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            if len(parts) < 8:
                continue
            ts.append(float(parts[0]))
            pos.append([float(parts[1]), float(parts[2]), float(parts[3])])
            quats.append([float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])])
    return (
        np.asarray(ts, dtype=np.float64),
        np.asarray(pos, dtype=np.float64),
        np.asarray(quats, dtype=np.float64),
    )


def quat_xyzw_to_rot(q):
    x, y, z, w = q / max(np.linalg.norm(q), 1e-12)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def load_euroc_gt_full(path: Path):
    ts, pos, quats_xyzw = [], [], []
    with path.open() as f:
        reader = csv.reader(f)
        for row in reader:
            if not row or row[0].startswith('#'):
                continue
            ts.append(int(row[0]) * 1e-9)
            pos.append([float(row[1]), float(row[2]), float(row[3])])
            # EuRoC GT quaternion order is qw, qx, qy, qz -> convert to xyzw
            quats_xyzw.append([float(row[5]), float(row[6]), float(row[7]), float(row[4])])
    return (
        np.asarray(ts, dtype=np.float64),
        np.asarray(pos, dtype=np.float64),
        np.asarray(quats_xyzw, dtype=np.float64),
    )


def umeyama_se3(src: np.ndarray, dst: np.ndarray):
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    xc = src - mu_s
    yc = dst - mu_d
    cov = (yc.T @ xc) / len(src)
    u, _, vt = np.linalg.svd(cov)
    s = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        s[2, 2] = -1.0
    r = u @ s @ vt
    t = mu_d - r @ mu_s
    return r, t


def eval_ate_rpe(est_tum: Path, gt_csv: Path, max_dt=0.02, rpe_dt=1.0):
    est_t, est_p, est_q = load_tum_full(est_tum)
    gt_t, gt_p, gt_q = load_euroc_gt_full(gt_csv)
    if len(est_t) < 10:
        return None
    idx = np.searchsorted(gt_t, est_t)
    m_t, m_ep, m_eq, m_gp, m_gq = [], [], [], [], []
    for k, i in enumerate(idx):
        best_i, best_dt = None, max_dt
        for cand in (i - 1, i):
            if 0 <= cand < len(gt_t):
                dt = abs(gt_t[cand] - est_t[k])
                if dt < best_dt:
                    best_dt = dt
                    best_i = cand
        if best_i is not None:
            m_t.append(est_t[k])
            m_ep.append(est_p[k])
            m_eq.append(est_q[k])
            m_gp.append(gt_p[best_i])
            m_gq.append(gt_q[best_i])
    if len(m_t) < 10:
        return None
    m_t = np.asarray(m_t)
    p_est = np.asarray(m_ep)
    p_gt = np.asarray(m_gp)
    q_est = np.asarray(m_eq)
    q_gt = np.asarray(m_gq)

    r, t = umeyama_se3(p_est, p_gt)
    p_aligned = (r @ p_est.T).T + t
    errs = np.linalg.norm(p_aligned - p_gt, axis=1)
    ate_rmse = math.sqrt(float(np.mean(errs ** 2)))
    path_len = float(np.sum(np.linalg.norm(np.diff(p_gt, axis=0), axis=1)))

    # 1-second RPE (translation m and rotation deg)
    rpe_trans_sq = []
    rpe_rot_sq = []
    j = 0
    n = len(m_t)
    for i in range(n):
        while j < n and (m_t[j] - m_t[i]) < rpe_dt:
            j += 1
        if j >= n or (m_t[j] - m_t[i]) > rpe_dt * 1.25:
            continue
        re_i = quat_xyzw_to_rot(q_est[i])
        re_j = quat_xyzw_to_rot(q_est[j])
        rg_i = quat_xyzw_to_rot(q_gt[i])
        rg_j = quat_xyzw_to_rot(q_gt[j])
        # Relative translation in frame i
        dt_e = re_i.T @ (p_est[j] - p_est[i])
        dt_g = rg_i.T @ (p_gt[j] - p_gt[i])
        rpe_trans_sq.append(float(np.sum((dt_e - dt_g) ** 2)))
        dr_e = re_i.T @ re_j
        dr_g = rg_i.T @ rg_j
        dr_err = dr_g.T @ dr_e
        cos_ang = np.clip((np.trace(dr_err) - 1.0) * 0.5, -1.0, 1.0)
        rpe_rot_sq.append(math.degrees(math.acos(cos_ang)) ** 2)

    rpe_t = math.sqrt(float(np.mean(rpe_trans_sq))) if rpe_trans_sq else float('nan')
    rpe_r = math.sqrt(float(np.mean(rpe_rot_sq))) if rpe_rot_sq else float('nan')
    return {
        'matched': len(p_est),
        'path_len_m': path_len,
        'ate_rmse_m': ate_rmse,
        'rpe_trans_1s_m': rpe_t,
        'rpe_rot_1s_deg': rpe_r,
    }


def eval_tron_metrics(est_tum: Path, vel_csv: Path):
    _, pos, _ = load_tum_full(est_tum)
    start_end_gap = float(np.linalg.norm(pos[-1] - pos[0])) if len(pos) >= 2 else float('nan')
    vels = []
    if vel_csv.is_file():
        with vel_csv.open() as f:
            reader = csv.DictReader(f)
            for row in reader:
                vels.append([float(row['vx_w']), float(row['vy_w']), float(row['vz_w'])])
    vels = np.asarray(vels, dtype=np.float64)
    if len(vels) >= 2:
        dv = np.linalg.norm(np.diff(vels, axis=0), axis=1)
        med_dv = float(np.median(dv))
        max_dv = float(np.max(dv))
        spikes_15 = int(np.sum(dv > 1.5))
    else:
        med_dv, max_dv, spikes_15 = float('nan'), float('nan'), -1
    return {
        'start_end_gap_m': start_end_gap,
        'med_dv_mps': med_dv,
        'max_dv_mps': max_dv,
        'spikes_gt_1p5': spikes_15,
    }


def parse_runner_summary(text: str):
    out = {}
    for key in (
        'valid', 'lost', 'invalid_ratio', 'edge_aligned', 'recovered_tracks',
        'hfnet_inferences', 'hfnet_failures', 'loop_closures', 'opt_kfs',
        'avg_track_len', 'inlier_rate', 'avg_tracked', 'stereo_rate',
        'stereo_epi_px', 'reproj_err_px', 'refine_shift_px', 'avg_frontend_ms', 'fe_p50_ms',
        'fe_p99_ms', 'inf_p50_ms', 'inf_p99_ms', 'avg_backend_ms',
        'td_correction_s', 'avg_frame_ms', 'frame_p50_ms', 'frame_p99_ms',
    ):
        m = re.search(rf'\b{key}=([-+0-9.eE]+)', text)
        if m:
            out[key] = float(m.group(1))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runner', type=Path, default=ROOT / 'build-ort/r680_vio_euroc_runner')
    parser.add_argument('--hfnet-model', type=Path, default=Path('/tmp/hfnet_assets/original.onnx'))
    parser.add_argument('--out-dir', type=Path, default=Path('/tmp/ab_hfnet_results'))
    parser.add_argument('--threads', type=int, default=6)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    euroc_cfg = ROOT / 'config/euroc_stereo_imu.yaml'
    tron_cfg = ROOT / 'datasets/tron_asl/vio_config.yaml'
    model = str(args.hfnet_model.resolve())
    thr = str(args.threads)

    # All pairs share 100% identical backend flags within each scenario!
    jobs = [
        # 1. Normal / slow baseline + Work Items #4 (refine) & #5 (stereo Option A vs B)
        ('V1_01_normal', 'klt', euroc_cfg, 'V1_01_easy', ['--frontend', 'klt', '--edge-mode', 'adaptive']),
        ('V1_01_normal', 'hfnet_A', euroc_cfg, 'V1_01_easy', ['--frontend', 'hfnet', '--hfnet-model', model, '--hfnet-stereo', 'klt', '--hfnet-threads', thr, '--edge-mode', 'adaptive']),
        ('V1_01_normal', 'hfnet_A_noref', euroc_cfg, 'V1_01_easy', ['--frontend', 'hfnet', '--hfnet-model', model, '--hfnet-stereo', 'klt', '--no-hfnet-refine', '--hfnet-threads', thr, '--edge-mode', 'adaptive']),
        ('V1_01_normal', 'hfnet_B', euroc_cfg, 'V1_01_easy', ['--frontend', 'hfnet', '--hfnet-model', model, '--hfnet-stereo', 'dual', '--hfnet-threads', thr, '--edge-mode', 'adaptive']),
        # 2. Online delta_td convergence check (Work Item #6)
        ('V1_01_td', 'klt_td', euroc_cfg, 'V1_01_easy', ['--frontend', 'klt', '--edge-mode', 'adaptive', '--enable-lm', '--inverse-depth', '--fej', '--dt-covariance', '--estimate-td']),
        ('V1_01_td', 'hfnet_A_td', euroc_cfg, 'V1_01_easy', ['--frontend', 'hfnet', '--hfnet-model', model, '--hfnet-stereo', 'klt', '--hfnet-threads', thr, '--edge-mode', 'adaptive', '--enable-lm', '--inverse-depth', '--fej', '--dt-covariance', '--estimate-td']),
        # 3. Fast rotation & motion blur
        ('V1_03_fast', 'klt', euroc_cfg, 'V1_03_difficult', ['--frontend', 'klt', '--edge-mode', 'adaptive']),
        ('V1_03_fast', 'hfnet_A', euroc_cfg, 'V1_03_difficult', ['--frontend', 'hfnet', '--hfnet-model', model, '--hfnet-stereo', 'klt', '--hfnet-threads', thr, '--edge-mode', 'adaptive']),
        ('V1_03_fast', 'hfnet_B', euroc_cfg, 'V1_03_difficult', ['--frontend', 'hfnet', '--hfnet-model', model, '--hfnet-stereo', 'dual', '--hfnet-threads', thr, '--edge-mode', 'adaptive']),
        # 4. Sudden illumination switch & polarity inversion
        ('V1_01_light', 'klt', euroc_cfg, 'V1_01_easy', ['--frontend', 'klt', '--light-stress', '--edge-mode', 'adaptive']),
        ('V1_01_light', 'klt_hybrid', euroc_cfg, 'V1_01_easy', ['--frontend', 'klt', '--enable-hybrid', '--hfnet-model', model, '--hfnet-threads', thr, '--light-stress', '--edge-mode', 'adaptive']),
        ('V1_01_light', 'hfnet_A', euroc_cfg, 'V1_01_easy', ['--frontend', 'hfnet', '--hfnet-model', model, '--hfnet-stereo', 'klt', '--hfnet-threads', thr, '--light-stress', '--edge-mode', 'adaptive']),
        ('V1_01_light', 'hfnet_B', euroc_cfg, 'V1_01_easy', ['--frontend', 'hfnet', '--hfnet-model', model, '--hfnet-stereo', 'dual', '--hfnet-threads', thr, '--light-stress', '--edge-mode', 'adaptive']),
        # 5. Closed loop / large hall with shared NetVLAD loop closure
        ('MH_03_loop', 'klt_loop', euroc_cfg, 'MH_03_medium', ['--frontend', 'klt', '--enable-loop', '--hfnet-model', model, '--hfnet-threads', thr, '--edge-mode', 'adaptive']),
        ('MH_03_loop', 'hfnet_A_loop', euroc_cfg, 'MH_03_medium', ['--frontend', 'hfnet', '--hfnet-model', model, '--hfnet-stereo', 'klt', '--hfnet-threads', thr, '--enable-loop', '--edge-mode', 'adaptive']),
        # 6. Extreme dark tunnel / 7G coaster (TRON)
        ('TRON_dark', 'klt', tron_cfg, 'tron_asl', ['--frontend', 'klt', '--edge-mode', 'adaptive']),
        ('TRON_dark', 'hfnet_A', tron_cfg, 'tron_asl', ['--frontend', 'hfnet', '--hfnet-model', model, '--hfnet-stereo', 'klt', '--hfnet-threads', thr, '--edge-mode', 'adaptive']),
    ]

    if args.workers >= 3:
        core_sets = ['0-5', '6-11', '12-17']
    elif args.workers == 2:
        core_sets = ['0-7', '8-15']
    else:
        core_sets = ['0-7']

    def run_one(idx, job):
        scenario, variant, cfg, seq, extra = job
        tag = f'{scenario}__{variant}'
        tum = args.out_dir / f'{tag}.tum'
        loop_tum = args.out_dir / f'{tag}.loop.tum'
        vel_csv = args.out_dir / f'{tag}.vel.csv'
        log_path = args.out_dir / f'{tag}.log'
        mav0 = ROOT / 'datasets' / seq / 'mav0'
        cores = core_sets[idx % len(core_sets)]
        if args.resume and log_path.is_file() and tum.is_file() and 'reproj_err_px=' in log_path.read_text():
            full_log = log_path.read_text()
        else:
            cmd = ['taskset', '-c', cores, str(args.runner.resolve()), str(cfg), str(mav0), str(tum), *extra]
            if '--enable-loop' in extra:
                cmd.extend(['--out-loop-tum', str(loop_tum)])
            if seq == 'tron_asl':
                cmd.extend(['--out-velocity', str(vel_csv)])
            res = subprocess.run(cmd, capture_output=True, text=True, check=True)
            full_log = res.stdout + '\n' + res.stderr
            log_path.write_text(full_log)
        stats = parse_runner_summary(full_log)
        record = {'scenario': scenario, 'variant': variant, 'seq': seq, 'stats': stats}
        gt = mav0 / 'state_groundtruth_estimate0/data.csv'
        if gt.is_file():
            record['odom_eval'] = eval_ate_rpe(tum, gt)
            if loop_tum.is_file():
                record['loop_eval'] = eval_ate_rpe(loop_tum, gt)
        elif seq == 'tron_asl':
            record['tron_eval'] = eval_tron_metrics(tum, vel_csv)
        print(f'[DONE] {tag}: ATE={record.get("odom_eval", {}).get("ate_rmse_m", "N/A")} '
              f'reproj={stats.get("reproj_err_px", 0):.2f}px '
              f'trk_len={stats.get("avg_track_len", 0):.1f} '
              f'inl={100*stats.get("inlier_rate", 0):.1f}% '
              f'p50/p99={stats.get("frame_p50_ms", 0):.1f}/{stats.get("frame_p99_ms", 0):.1f}ms',
              flush=True)
        return record

    results = [None] * len(jobs)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_one, i, j): i for i, j in enumerate(jobs)}
        for f in concurrent.futures.as_completed(futs):
            i = futs[f]
            results[i] = f.result()

    out_json = args.out_dir / 'summary.json'
    out_json.write_text(json.dumps(results, indent=2))
    print(f'\nSaved full results to {out_json}')


if __name__ == '__main__':
    main()
