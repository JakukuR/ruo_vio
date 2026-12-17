#!/usr/bin/env python3
"""Exercise stereo tracking, stationary detection and bias learning on a rendered plane."""
import argparse
import csv
import io
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import yaml


def config():
    source = Path(__file__).resolve().parents[1] / "config/euroc_hf_direct.yaml"
    cfg = yaml.safe_load(source.read_text())
    camera = dict(width=640, height=400, fx=350., fy=350., cx=320., cy=200.,
                  model="pinhole_radtan", distortion=[0.] * 4)
    right = np.eye(4)
    right[0, 3] = .08
    cfg["rig"] = dict(left=camera, right=dict(camera), t_b_c0=np.eye(4).ravel().tolist(),
                      t_b_c1=right.ravel().tolist(), cam_imu_time_offset_s=0.)
    cfg["backend"].update(max_lm_trials=3, hold_confirmed_rest=True)
    return cfg


def packets(stream, rate, bias, accel_bias=0., travel=0., plane_z=3.5, texture_seed=1729,
            imu_seed=387, matched_texture=False):
    # By default the plane has 100 texels per metre. The rig rotates around world up
    # (initial camera -Y) and optionally moves along initial camera X.
    scale = 350. / plane_z if matched_texture else 100.
    rng = np.random.default_rng(texture_seed)
    # Keep the full field of view on the plane even in the distant controls.
    h, w_tex = (730, 1020) if plane_z <= 4.5 else (1600, 2600)
    texture = cv2.GaussianBlur(rng.integers(0, 256, (h, w_tex), np.uint8), (5, 5), 1.)
    for _ in range(round(800 * h * w_tex / (730 * 1020))):
        x, y = rng.integers(0, [w_tex - 10, h - 20])
        end = (x + int(rng.integers(5, 24)), y + int(rng.integers(5, 24)))
        cv2.rectangle(texture, (x, y), end, int(rng.integers(10, 245)), -1)
    v, u = np.mgrid[:400, :640].astype("float32")
    u, v = (u - 320) / 350, (v - 200) / 350
    rng = np.random.default_rng(imu_seed)
    yaw = 0.
    for i in range(160):
        t = 1_000_000_000 + i * 50_000_000
        w = rate if 40 < i <= 120 else 0.
        yaw += .05 * w
        stream.write(struct.pack("<qI", t, 10))
        for k in range(10):
            measured = w + (bias if i > 40 else 0.)
            imu = np.array([0., -measured, 0., 0., -9.80665, 0.]) + rng.normal(0., .001, 6)
            phase = (i - 40) * .05 - (9 - k) * .005
            if phase > 0:
                imu[3] += accel_bias
            if 0 < phase <= 4 and travel:
                ax = .5 * travel * (np.pi / 4)**2 * np.cos(np.pi * phase / 4)
                imu[3] += ax * np.cos(rate * phase)
                imu[5] -= ax * np.sin(rate * phase)
            stream.write(struct.pack("<q6d", t - (9 - k) * 5_000_000, *imu))
        c, s = np.cos(yaw), np.sin(yaw)
        dx = .5 * travel * (1 - np.cos(np.pi * np.clip((i - 40) / 80, 0., 1.)))
        for baseline in (0., .08):
            depth = (plane_z - s * baseline) / (s * u + c)
            x = w_tex // 2 + scale * (dx + depth * (c * u - s) + c * baseline)
            y = h // 2 + scale * depth * v
            stream.write(cv2.remap(texture, x, y, cv2.INTER_CUBIC).tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, required=True, help="Local vio_las2_runner")
    parser.add_argument("--model", type=Path, required=True, help="Local HF-Net ONNX model")
    parser.add_argument("--motion", action="store_true",
                        help="Include residual acceleration bias and lateral motion controls")
    parser.add_argument("--depth-sweep", action="store_true",
                        help="Separate distant-plane controls at 5.5, 7 and 10 m")
    parser.add_argument("--matched-texture", action="store_true",
                        help="Hold projected texture scale and random seeds fixed across depths")
    args = parser.parse_args()
    if args.matched_texture and not args.depth_sweep:
        parser.error("--matched-texture requires --depth-sweep")
    if args.depth_sweep:
        args.motion = True
    cv2.setNumThreads(1)
    out = csv.writer(sys.stdout, lineterminator="\n")
    columns = ["case", "valid", "true_deg", "at_stop_deg", "after_rest_deg"]
    trials = [("right", -.018, 0., 0., 0.), ("left", .012, 0., 0., 0.), ("bias", 0., .012, 0., 0.)]
    if args.motion:
        columns += ["travel_m", "stop_error_mm", "rest_error_mm", "turn_p95_ms"]
        trials += [("right_acc", -.018, 0., .06, 0.), ("left_acc", .012, 0., -.06, 0.),
                   ("slide", 0., 0., 0., .4), ("turn_slide", .018, 0., 0., .4),
                   ("turn_slide_reverse", -.018, 0., 0., -.4)]
        for sign, direction in [(1, "positive"), (-1, "negative")]:
            for cm in (20, 30, 50, 60):
                rate = -sign * .014 if cm == 60 else 0.
                trials.append((f"slide_{direction}_{cm}cm", rate, 0., 0., sign * cm / 100))
    # Independently change texture, IMU noise and plane distance.
    scenes = [(trials, ())]
    if args.motion:
        far = [(f"far_{v}_{w}", w, 0., 0., v) for v, w in (
            (.35, 0.), (-.35, 0.), (.35, .02), (-.35, -.02), (0., .02), (0., -.02))]
        scenes.append((far, (4.5, 6131, 948)))
    if args.depth_sweep:
        scenes = []
        for index, depth in enumerate((5.5, 7., 10.)):
            controls = [(f"z{depth}_{w}_{v}", w, 0., 0., v)
                        for w, v in ((.016, 0.), (-.016, 0.), (.016, .28), (-.016, -.28))]
            seed_offset = 0 if args.matched_texture else index
            scenes.append((controls, (depth, 917 + seed_offset, 872 + seed_offset,
                                      args.matched_texture)))
    out.writerow(columns)
    with TemporaryDirectory() as folder:
        path = Path(folder) / "rig.yaml"
        path.write_text(yaml.safe_dump(config()))
        cases = ((trial, scene) for group, scene in scenes for trial in group)
        for (name, rate, bias, accel_bias, travel), scene in cases:
            with (Path(folder) / "sensor.packets").open("w+b") as stream:
                packets(stream, rate, bias, accel_bias, travel, *scene)
                stream.seek(0)
                run = subprocess.run([args.runner.resolve(), path, args.model, "--threads", "3"],
                                     stdin=stream, stdout=subprocess.PIPE, check=True)
            rows = np.loadtxt(io.BytesIO(run.stdout))
            if rows.shape != (160, 24) or not np.array_equal(rows[:, 0], np.arange(160)):
                raise ValueError(f"Unexpected runner output for {name}")
            if not np.all(rows[[40, 120, 159], 3]):
                raise ValueError(f"Missing evaluation poses for {name}")
            rotations = Rotation.from_quat(rows[:, 10:14])
            delta = rotations[[120, 159]] * rotations[40].inv()
            angles = np.rad2deg(delta.as_rotvec()[:, 2])
            result = [name, int(rows[:, 3].sum()), np.rad2deg(4 * rate), *angles]
            if args.motion:
                disp = rotations[40].inv().apply(rows[[120, 159], 7:10] - rows[40, 7:10])
                errors = 1000 * np.linalg.norm(disp - [travel, 0., 0.], axis=1)
                result += [travel, *errors, np.percentile(rows[41:121, 23], 95)]
            out.writerow(result)


if __name__ == "__main__":
    main()
