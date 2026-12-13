#!/usr/bin/env python3
"""Create deterministic EuRoC stress cases with the original timestamps and ground truth.

Use a new output directory. Most files are symlinks to the input sequence.
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import yaml


def disturb_imu(source, target, case, seed):
    rng = np.random.default_rng(seed)
    target.parent.mkdir()
    with source.open() as src, target.open("w") as dst:
        reader = csv.reader(src)
        writer = csv.writer(dst)
        writer.writerow(next(reader))
        for i, row in enumerate(reader):
            if i == 0:
                start = int(row[0])
            t = (int(row[0]) - start) * 1e-9
            x = np.array(row[1:], dtype=float)
            if case in ("spikes", "combined") and i >= 600 and i % 239 in (0, 1):
                event = i // 239
                if i % 239 == 0 or event % 4 == 0:
                    if i % 239 == 0:
                        signs = rng.choice([-1., 1.], size=2)
                    x[event % 3] += 7.5 * signs[0]
                    x[3 + (event+1) % 3] += 40 * signs[1]
            if case in ("vibration", "combined") and t > 4.:
                # A two-tone sensor disturbance, unrelated to the image motion.
                phase = 2*np.pi * t * np.array([73., 81., 73.]) + np.array([0., .65, 1.6])
                x[:3] += .21 * np.sin(phase)
                x[3:] += 3.8 * np.cos(phase)
            writer.writerow([row[0], *x])


def moving_plane(src, dst, seed):
    rng = np.random.default_rng(seed)
    texture = rng.integers(25, 225, (280, 400), dtype=np.uint8)
    for _ in range(270):
        u, v = rng.integers([0, 0], [395, 275])
        cv2.rectangle(texture, (u, v), (u + rng.integers(6, 42), v + rng.integers(6, 34)),
                      int(rng.choice([10, 245])), -1)
    texture = cv2.GaussianBlur(texture, (5, 5), 1.)
    grid = np.float32([[0, 0], [399, 0], [399, 279], [0, 279]])
    # The same plane moves in the left camera frame. Project its corners into
    # each calibrated eye, then use a homography inside the quadrilateral.
    with (src / "cam0/data.csv").open() as rows:
        start = int(next(r for r in csv.reader(rows) if r and not r[0].startswith("#"))[0])
    for eye in ("cam0", "cam1"):
        camera = yaml.safe_load((src / eye / "sensor.yaml").read_text())
        pose = np.array(camera["T_BS"]["data"]).reshape(4, 4)
        if eye == "cam0":
            left = pose
        transform = np.linalg.inv(pose) @ left
        fx, fy, cx, cy = camera["intrinsics"]
        k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]])
        dist = np.array(camera["distortion_coefficients"])
        data = dst / eye / "data"
        data.mkdir(parents=True)
        for name in ["sensor.yaml", "data.csv"]:
            (dst / eye / name).symlink_to(src / eye / name)
        with (src / eye / "data.csv").open() as rows:
            for row in csv.reader(rows):
                if not row or row[0].startswith("#"):
                    continue
                # Use a common 20 Hz clock so dropped frames cannot desynchronize the plane.
                i = round((int(row[0]) - start) / 50_000_000)
                path = src / eye / "data" / row[1]
                dest = data / row[1]
                if not (220 <= i < 460 or 990 <= i < 1150):
                    dest.symlink_to(path)
                    continue
                center = [.34*np.sin(.063*i), .12*np.cos(.047*i), 1.35 + .09*np.sin(.04*i)]
                corners = np.c_[(grid-[200, 140])*.003, np.zeros(4)] + center
                uv, _ = cv2.projectPoints(corners, transform[:3, :3], transform[:3, 3], k, dist)
                h = cv2.getPerspectiveTransform(grid, uv.astype('f'))
                frame = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                cv2.warpPerspective(texture, h, frame.shape[::-1], dst=frame,
                                    borderMode=cv2.BORDER_TRANSPARENT)
                if not cv2.imwrite(str(dest), frame, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                    raise OSError(dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mav0", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=73)
    args = p.parse_args()
    cv2.setNumThreads(1)
    src = args.mav0.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    for case in ["spikes", "vibration", "dynamic", "combined"]:
        root = out / case / "mav0"
        root.mkdir(parents=True)
        (root / "state_groundtruth_estimate0").symlink_to(src / "state_groundtruth_estimate0")
        if case == "dynamic":
            (root / "imu0").symlink_to(src / "imu0")
            moving_plane(src, root, args.seed)
        else:
            disturb_imu(src / "imu0/data.csv", root / "imu0/data.csv", case, args.seed)
            images = out / "dynamic/mav0" if case == "combined" else src
            for eye in ["cam0", "cam1"]:
                (root / eye).symlink_to(images / eye)


if __name__ == "__main__":
    main()
