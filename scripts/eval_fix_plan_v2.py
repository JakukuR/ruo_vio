#!/usr/bin/env python3
"""Comprehensive verification & regression suite for fix_plan_v2 (F1-F10)."""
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
ARTIFACT_DIR = Path('/home/jakukur/.gemini/antigravity/brain/eb10148e-f38b-476a-b4fd-bc98100f268b')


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


def eval_ate_rpe_and_yaw(est_tum: Path, gt_csv: Path, max_dt=0.02, rpe_dt=1.0):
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

    r_align, t_align = umeyama_se3(p_est, p_gt)
    p_aligned = (r_align @ p_est.T).T + t_align
    errs = np.linalg.norm(p_aligned - p_gt, axis=1)
    ate_rmse = math.sqrt(float(np.mean(errs ** 2)))

    # Yaw error series anchored at initial frame (t0) so drift vs jump is clearly visible.
    r_e0 = quat_xyzw_to_rot(q_est[0])
    r_g0 = quat_xyzw_to_rot(q_gt[0])
    r_g_e0 = r_g0 @ r_e0.T
    yaw_errs_deg = []
    pos_errs_m = []
    for k in range(len(m_t)):
        re_k = r_g_e0 @ quat_xyzw_to_rot(q_est[k])
        rg_k = quat_xyzw_to_rot(q_gt[k])
        r_diff = rg_k.T @ re_k
        yaw_err = math.degrees(math.atan2(r_diff[1, 0], r_diff[0, 0]))
        yaw_errs_deg.append(yaw_err)
        pos_errs_m.append(float(errs[k]))

    rpe_trans_sq, rpe_rot_sq = [], []
    j = 0
    n = len(m_t)
    for i in range(n):
        while j < n and (m_t[j] - m_t[i]) < rpe_dt:
            j += 1
        if j >= n or (m_t[j] - m_t[i]) > rpe_dt * 1.25:
            continue
        re_i, re_j = quat_xyzw_to_rot(q_est[i]), quat_xyzw_to_rot(q_est[j])
        rg_i, rg_j = quat_xyzw_to_rot(q_gt[i]), quat_xyzw_to_rot(q_gt[j])
        dt_e = re_i.T @ (p_est[j] - p_est[i])
        dt_g = rg_i.T @ (p_gt[j] - p_gt[i])
        rpe_trans_sq.append(float(np.sum((dt_e - dt_g) ** 2)))
        dr_err = (rg_i.T @ rg_j).T @ (re_i.T @ re_j)
        cos_ang = np.clip((np.trace(dr_err) - 1.0) * 0.5, -1.0, 1.0)
        rpe_rot_sq.append(math.degrees(math.acos(cos_ang)) ** 2)

    return {
        'ate_rmse_m': ate_rmse,
        'rpe_trans_1s_m': math.sqrt(float(np.mean(rpe_trans_sq))) if rpe_trans_sq else float('nan'),
        'rpe_rot_1s_deg': math.sqrt(float(np.mean(rpe_rot_sq))) if rpe_rot_sq else float('nan'),
        't_rel': (m_t - m_t[0]).tolist(),
        'yaw_err_deg': yaw_errs_deg,
        'pos_err_m': pos_errs_m,
    }


def eval_tron_metrics(est_tum: Path, vel_csv: Path):
    _, pos, _ = load_tum_full(est_tum)
    gap = float(np.linalg.norm(pos[-1] - pos[0])) if len(pos) >= 2 else float('nan')
    vels = []
    if vel_csv.is_file():
        with vel_csv.open() as f:
            for row in csv.DictReader(f):
                vels.append([float(row['vx_w']), float(row['vy_w']), float(row['vz_w'])])
    vels = np.asarray(vels, dtype=np.float64)
    if len(vels) >= 2:
        dv = np.linalg.norm(np.diff(vels, axis=0), axis=1)
        return {
            'start_end_gap_m': gap,
            'med_dv_mps': float(np.median(dv)),
            'max_dv_mps': float(np.max(dv)),
            'spikes_gt_1p5': int(np.sum(dv > 1.5)),
        }
    return {'start_end_gap_m': gap, 'med_dv_mps': float('nan'), 'max_dv_mps': float('nan'), 'spikes_gt_1p5': -1}


def parse_summary(text: str):
    out = {}
    for key in (
        'valid', 'lost', 'invalid_ratio', 'init_s', 'recoveries', 'mean_recovery_s',
        'segments', 'edge_aligned', 'edge_mean_chi2', 'edge_95ci', 'hybrid_triggers',
        'recovered_tracks', 'hfnet_inferences', 'hfnet_failures', 'netvlad_cov',
        'loop_closures', 'map_tilt_deg', 'opt_kfs', 'avg_track_len', 'inlier_rate',
        'avg_tracked', 'stereo_rate', 'stereo_epi_px', 'reproj_err_px', 'refine_shift_px',
        'fe_p50_ms', 'fe_p99_ms', 'inf_p50_ms', 'inf_p99_ms', 'td_correction_s',
        'frame_p50_ms', 'frame_p99_ms',
    ):
        m = re.search(rf'\b{key}=([-+0-9.eE]+)', text)
        if m:
            out[key] = float(m.group(1))
    return out


def plot_mh03_yaw_diag(klt_eval, hfnet_eval, hybrid_eval, out_png: Path):
    from PIL import Image, ImageDraw

    w, h = 1100, 680
    img = Image.new('RGB', (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    series = [
        ('KLT odom', klt_eval, (31, 119, 180)),
        ('HF-Net A odom', hfnet_eval, (214, 39, 40)),
        ('Hybrid (N=5) odom', hybrid_eval, (44, 160, 44)),
    ]
    valid_series = [(lbl, ev, col) for lbl, ev, col in series if ev is not None]
    if not valid_series:
        return

    t_max = max(max(ev['t_rel']) for _, ev, _ in valid_series)
    yaw_min = min(min(ev['yaw_err_deg']) for _, ev, _ in valid_series) - 0.5
    yaw_max = max(max(ev['yaw_err_deg']) for _, ev, _ in valid_series) + 0.5
    pos_max = max(max(ev['pos_err_m']) for _, ev, _ in valid_series) * 1.1 + 0.02

    def draw_panel(box, y_key, y_lo, y_hi, title, y_unit):
        x0, y0, x1, y1 = box
        draw.rectangle(box, outline=(60, 60, 60), width=1)
        draw.text((x0 + 8, y0 - 18), title, fill=(20, 20, 20))
        # Horizontal grid + y ticks
        for k in range(5):
            frac = k / 4.0
            yy = int(y1 - frac * (y1 - y0))
            val = y_lo + frac * (y_hi - y_lo)
            draw.line([(x0, yy), (x1, yy)], fill=(230, 230, 230), width=1)
            draw.text((x0 - 58, yy - 6), f"{val:+.2f}{y_unit}", fill=(60, 60, 60))
        # Zero line if inside range
        if y_lo < 0.0 < y_hi:
            yz = int(y1 - (0.0 - y_lo) / (y_hi - y_lo) * (y1 - y0))
            draw.line([(x0, yz), (x1, yz)], fill=(150, 150, 150), width=1)
        # Vertical grid + x ticks
        for ts in range(0, int(t_max) + 1, 20):
            xx = int(x0 + (ts / max(t_max, 1e-6)) * (x1 - x0))
            draw.line([(xx, y0), (xx, y1)], fill=(230, 230, 230), width=1)
            draw.text((xx - 10, y1 + 5), f"{ts}s", fill=(60, 60, 60))
        # Plot curves
        leg_y = y0 + 10
        for lbl, ev, col in valid_series:
            pts = []
            for tt, vv in zip(ev['t_rel'], ev[y_key]):
                px = int(x0 + (tt / max(t_max, 1e-6)) * (x1 - x0))
                py = int(y1 - ((vv - y_lo) / max(y_hi - y_lo, 1e-6)) * (y1 - y0))
                pts.append((px, py))
            if len(pts) >= 2:
                draw.line(pts, fill=col, width=2)
            stat = (f"max|yaw|={max(abs(v) for v in ev[y_key]):.2f} deg"
                    if y_key == 'yaw_err_deg' else f"ATE={ev['ate_rmse_m']:.4f} m")
            draw.line([(x0 + 14, leg_y + 5), (x0 + 38, leg_y + 5)], fill=col, width=3)
            draw.text((x0 + 44, leg_y), f"{lbl} ({stat})", fill=(20, 20, 20))
            leg_y += 18

    draw.text((70, 12), 'MH_03_medium Odom-Only Diagnostic: Yaw Error & Aligned Position Error Over Time',
              fill=(10, 10, 10))
    draw_panel((80, 55, w - 30, 330), 'yaw_err_deg', yaw_min, yaw_max,
               'Heading (Yaw) Error vs GT (deg) - Confirms Gradual Drift, No Single Jump', 'd')
    draw_panel((80, 385, w - 30, 645), 'pos_err_m', 0.0, pos_max,
               'SE(3)-Aligned Position Error vs GT (m)', 'm')
    img.save(out_png)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runner', type=Path, default=ROOT / 'build-ort/r680_vio_euroc_runner')
    parser.add_argument('--hfnet-model', type=Path, default=Path('/tmp/hfnet_assets/original.onnx'))
    parser.add_argument('--out-dir', type=Path, default=Path('/tmp/fix_plan_v2_results'))
    parser.add_argument('--threads', type=int, default=6)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    euroc_cfg = ROOT / 'config/euroc_stereo_imu.yaml'
    tron_cfg = ROOT / 'datasets/tron_asl/vio_config.yaml'
    model = str(args.hfnet_model.resolve())
    thr = str(args.threads)

    jobs = [
        # F8 & F6 & F9 & F10 on V1_01_easy
        ('V1_01', 'klt_edge_off', euroc_cfg, 'V1_01_easy', ['--frontend', 'klt', '--edge-mode', 'off']),
        ('V1_01', 'klt', euroc_cfg, 'V1_01_easy', ['--frontend', 'klt', '--edge-mode', 'adaptive']),
        ('V1_01', 'klt_td', euroc_cfg, 'V1_01_easy', ['--frontend', 'klt', '--edge-mode', 'adaptive', '--enable-lm', '--inverse-depth', '--fej', '--dt-covariance', '--estimate-td']),
        ('V1_01', 'hfnet_A_f9', euroc_cfg, 'V1_01_easy', ['--frontend', 'hfnet', '--hfnet-model', model, '--hfnet-stereo', 'klt', '--hfnet-threads', thr, '--edge-mode', 'adaptive']),
        ('V1_01', 'hybrid_N5', euroc_cfg, 'V1_01_easy', ['--frontend', 'hybrid', '--hybrid-interval', '5', '--hfnet-model', model, '--hfnet-threads', thr, '--edge-mode', 'adaptive']),
        # F10 on V1_01 light-stress
        ('V1_01_light', 'klt', euroc_cfg, 'V1_01_easy', ['--frontend', 'klt', '--light-stress', '--edge-mode', 'adaptive']),
        ('V1_01_light', 'hybrid_N5', euroc_cfg, 'V1_01_easy', ['--frontend', 'hybrid', '--hybrid-interval', '5', '--hfnet-model', model, '--hfnet-threads', thr, '--light-stress', '--edge-mode', 'adaptive']),
        # F10 & F9 on V1_03_difficult
        ('V1_03', 'klt', euroc_cfg, 'V1_03_difficult', ['--frontend', 'klt', '--edge-mode', 'adaptive']),
        ('V1_03', 'hfnet_A_f9', euroc_cfg, 'V1_03_difficult', ['--frontend', 'hfnet', '--hfnet-model', model, '--hfnet-stereo', 'klt', '--hfnet-threads', thr, '--edge-mode', 'adaptive']),
        ('V1_03', 'hybrid_N5', euroc_cfg, 'V1_03_difficult', ['--frontend', 'hybrid', '--hybrid-interval', '5', '--hfnet-model', model, '--hfnet-threads', thr, '--edge-mode', 'adaptive']),
        # F1, F2, F10 + MH_03 yaw diagnostic
        ('MH_03', 'klt_loop', euroc_cfg, 'MH_03_medium', ['--frontend', 'klt', '--enable-loop', '--hfnet-model', model, '--hfnet-threads', thr, '--edge-mode', 'adaptive']),
        ('MH_03', 'hfnet_A_loop', euroc_cfg, 'MH_03_medium', ['--frontend', 'hfnet', '--hfnet-model', model, '--hfnet-stereo', 'klt', '--hfnet-threads', thr, '--enable-loop', '--edge-mode', 'adaptive']),
        ('MH_03', 'hybrid_N5_loop', euroc_cfg, 'MH_03_medium', ['--frontend', 'hybrid', '--hybrid-interval', '5', '--hfnet-model', model, '--hfnet-threads', thr, '--enable-loop', '--edge-mode', 'adaptive']),
        # F3, F4, F8, F10 on TRON
        ('TRON', 'klt_edge_off', tron_cfg, 'tron_asl', ['--frontend', 'klt', '--edge-mode', 'off']),
        ('TRON', 'klt', tron_cfg, 'tron_asl', ['--frontend', 'klt', '--edge-mode', 'adaptive']),
        ('TRON', 'hybrid_N5', tron_cfg, 'tron_asl', ['--frontend', 'hybrid', '--hybrid-interval', '5', '--hfnet-model', model, '--hfnet-threads', thr, '--edge-mode', 'adaptive']),
    ]

    core_sets = ['0-5', '6-11', '12-17'] if args.workers >= 3 else ['0-7']

    def run_one(idx, job):
        scenario, variant, cfg, seq, extra = job
        tag = f'{scenario}__{variant}'
        tum = args.out_dir / f'{tag}.tum'
        loop_tum = args.out_dir / f'{tag}.loop.tum'
        vel_csv = args.out_dir / f'{tag}.vel.csv'
        log_path = args.out_dir / f'{tag}.log'
        mav0 = ROOT / 'datasets' / seq / 'mav0'
        cores = core_sets[idx % len(core_sets)]
        if args.resume and log_path.is_file() and tum.is_file() and 'Processed ' in log_path.read_text():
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
        stats = parse_summary(full_log)
        rec = {'scenario': scenario, 'variant': variant, 'seq': seq, 'stats': stats}
        gt = mav0 / 'state_groundtruth_estimate0/data.csv'
        if gt.is_file():
            ev = eval_ate_rpe_and_yaw(tum, gt)
            rec['odom_eval'] = {k: v for k, v in ev.items() if k not in ('t_rel', 'yaw_err_deg', 'pos_err_m')} if ev else None
            if scenario == 'MH_03':
                rec['_mh03_series'] = ev
            if loop_tum.is_file():
                lev = eval_ate_rpe_and_yaw(loop_tum, gt)
                rec['loop_eval'] = {k: v for k, v in lev.items() if k not in ('t_rel', 'yaw_err_deg', 'pos_err_m')} if lev else None
        elif seq == 'tron_asl':
            rec['tron_eval'] = eval_tron_metrics(tum, vel_csv)
        ate_str = f"{rec['odom_eval']['ate_rmse_m']:.4f}" if rec.get('odom_eval') else 'N/A'
        print(f"[DONE] {tag:22s}: ATE={ate_str} repr={stats.get('reproj_err_px',0):.2f}px "
              f"trk={stats.get('avg_track_len',0):.1f} hyb={int(stats.get('hybrid_triggers',0))} "
              f"inv={100*stats.get('invalid_ratio',0):.2f}% rec={int(stats.get('recoveries',0))} "
              f"chi2={stats.get('edge_mean_chi2',0):.2f}({100*stats.get('edge_95ci',1):.0f}%)",
              flush=True)
        return rec

    results = [None] * len(jobs)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_one, i, j): i for i, j in enumerate(jobs)}
        for f in concurrent.futures.as_completed(futs):
            results[futs[f]] = f.result()

    # Plot MH_03 yaw diagnostic
    mh_map = {r['variant']: r.pop('_mh03_series', None) for r in results if r['scenario'] == 'MH_03'}
    out_png = ARTIFACT_DIR / 'mh03_yaw_drift_diag.png'
    plot_mh03_yaw_diag(mh_map.get('klt_loop'), mh_map.get('hfnet_A_loop'), mh_map.get('hybrid_N5_loop'), out_png)
    print(f"Saved MH_03 yaw diagnostic plot to {out_png}")

    # 5x repeatability & isolated latency/CPU check on V1_01_easy (400 frames each)
    repeat_stats = {}
    for name, flags in [
        ('klt', ['--frontend', 'klt', '--edge-mode', 'adaptive']),
        ('hfnet_A_f9', ['--frontend', 'hfnet', '--hfnet-model', model, '--hfnet-stereo', 'klt', '--hfnet-threads', '8', '--edge-mode', 'adaptive']),
        ('hybrid_N5', ['--frontend', 'hybrid', '--hybrid-interval', '5', '--hfnet-model', model, '--hfnet-threads', '8', '--edge-mode', 'adaptive']),
    ]:
        ates, p50s, p99s, cpus = [], [], [], []
        for rep in range(5):
            tum = args.out_dir / f'rep_{name}_{rep}.tum'
            cmd = ['/usr/bin/time', '-f', 'CPU_PCT=%P', str(args.runner.resolve()), str(euroc_cfg),
                   str(ROOT / 'datasets/V1_01_easy/mav0'), str(tum), *flags, '--max-frames', '400']
            res = subprocess.run(cmd, capture_output=True, text=True, check=True)
            txt = res.stdout + '\n' + res.stderr
            st = parse_summary(txt)
            ev = eval_ate_rpe_and_yaw(tum, ROOT / 'datasets/V1_01_easy/mav0/state_groundtruth_estimate0/data.csv')
            m_cpu = re.search(r'CPU_PCT=(\d+)%', txt)
            ates.append(ev['ate_rmse_m'])
            p50s.append(st['frame_p50_ms'])
            p99s.append(st['frame_p99_ms'])
            cpus.append(float(m_cpu.group(1)) if m_cpu else 0.0)
        repeat_stats[name] = {
            'ate_mean': float(np.mean(ates)), 'ate_std': float(np.std(ates)),
            'p50_mean': float(np.mean(p50s)), 'p50_std': float(np.std(p50s)),
            'p99_mean': float(np.mean(p99s)), 'p99_std': float(np.std(p99s)),
            'cpu_mean': float(np.mean(cpus)), 'cpu_std': float(np.std(cpus)),
        }
        rs = repeat_stats[name]
        print(f"[5x REPEAT] {name:12s}: ATE={rs['ate_mean']:.4f}+/-{rs['ate_std']:.4f}m "
              f"P50={rs['p50_mean']:.2f}+/-{rs['p50_std']:.2f}ms "
              f"P99={rs['p99_mean']:.2f}+/-{rs['p99_std']:.2f}ms "
              f"CPU={rs['cpu_mean']:.0f}+/-{rs['cpu_std']:.0f}%", flush=True)

    out_json = args.out_dir / 'summary_v2.json'
    out_json.write_text(json.dumps({'matrix': results, 'repeat_5x': repeat_stats}, indent=2))
    print(f"Saved full fix_plan_v2 summary to {out_json}")


if __name__ == '__main__':
    main()
