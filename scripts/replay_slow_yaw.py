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


def packets(stream, rate, bias):
    # Plane at Z=3.5 m, 100 texels per metre. The left optical centre is
    # fixed. Each eye rotates around world up (initial camera -Y).
    rng = np.random.default_rng(1729)
    texture = cv2.GaussianBlur(rng.integers(0, 256, (730, 1020), np.uint8), (5, 5), 1.)
    for _ in range(800):
        x, y = rng.integers(0, [1010, 710])
        end = (x + int(rng.integers(5, 24)), y + int(rng.integers(5, 24)))
        cv2.rectangle(texture, (x, y), end, int(rng.integers(10, 245)), -1)
    v, u = np.mgrid[:400, :640].astype("float32")
    u, v = (u - 320) / 350, (v - 200) / 350
    rng = np.random.default_rng(387)
    yaw = 0.
    for i in range(160):
        t = 1_000_000_000 + i * 50_000_000
        w = rate if 40 < i <= 120 else 0.
        yaw += .05 * w
        stream.write(struct.pack("<qI", t, 10))
        for k in range(10):
            measured = w + (bias if i > 40 else 0.)
            imu = np.array([0., -measured, 0., 0., -9.80665, 0.]) + rng.normal(0., .001, 6)
            stream.write(struct.pack("<q6d", t - (9 - k) * 5_000_000, *imu))
        c, s = np.cos(yaw), np.sin(yaw)
        for baseline in (0., .08):
            depth = (3.5 - s * baseline) / (s * u + c)
            x = 510 + 100 * (depth * (c * u - s) + c * baseline)
            y = 365 + 100 * depth * v
            stream.write(cv2.remap(texture, x, y, cv2.INTER_CUBIC).tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, required=True, help="Local vio_las2_runner")
    parser.add_argument("--model", type=Path, required=True, help="Local HF-Net ONNX model")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["case", "valid", "true_deg", "at_stop_deg", "after_rest_deg"])
    with TemporaryDirectory() as folder:
        path = Path(folder) / "rig.yaml"
        path.write_text(yaml.safe_dump(config()))
        for name, rate, bias in [("right", -.018, 0.), ("left", .012, 0.), ("bias", 0., .012)]:
            with (Path(folder) / "sensor.packets").open("w+b") as stream:
                packets(stream, rate, bias)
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
            out.writerow([name, int(rows[:, 3].sum()), np.rad2deg(4 * rate), *angles])


if __name__ == "__main__":
    main()
