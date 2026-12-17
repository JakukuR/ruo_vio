#!/usr/bin/env python3
"""Replay controlled vertical motions through HF-Direct and the separate ride estimator."""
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
import yaml

from cabin_motion import estimate_ride
from replay_slow_yaw import config


def pulse(x):
    # Each raised cosine has unit area over one second.
    return 1. - np.cos(2 * np.pi * x) if 0. < x < 1. else 0.


def generate(stream, speed, coast, mode, seed, *, area=1., blackout=None):
    rng = np.random.default_rng(seed)
    # Fixed camera and cabin. The control views a stationary wall during ascent.
    texture = cv2.GaussianBlur(rng.integers(0, 256, (1600, 700), np.uint8), (5, 5), 1.)
    # Corners at multiple scales provide persistent HF-Net landmarks.
    visual = np.random.default_rng(seed + 100)
    for _ in range(1200):
        x, y = visual.integers([0, 0], [690, 1590])
        dx, dy = visual.integers(5, 30, 2)
        cv2.rectangle(texture, (x, y), (x + dx, y + dy), int(visual.integers(10, 245)), -1)
    velocity = position = 0.
    for frame in range(int(20 * (6 + coast))):
        stamp = (frame + 1) * 50_000_000
        stream.write(struct.pack("<qI", stamp, 10))
        for j in range(10):
            ts = stamp - (9 - j) * 5_000_000
            t = ts * 1e-9
            phase = t - 2.
            brake = 0. if mode == "unfinished" else pulse(phase - 1. - coast)
            a = speed * (pulse(phase) - brake)
            if mode == "trapezoid":
                def ramp(x):
                    return max(0., min(1., x/.2, (1.-x)/.2)) / .8
                a = speed * (ramp(phase) - ramp(phase - 1. - coast))
            elif mode == "bump":
                # Vertical oscillation with zero net displacement and velocity.
                a = 2. * np.cos(10*np.pi*phase) if 0. < phase <= 1. else 0.
            velocity += a * .005
            position += velocity * .005
            reading = np.array([0., 0., 0., .02, -9.80665 - a - .06, -.01])
            reading += rng.normal(0., [.001] * 3 + [.025] * 3)
            if mode in ("bias", "long_bias"):
                reading[4] -= .008 * t
            stream.write(struct.pack("<q6d", ts, *reading))
        y = 800 - round(100 * position) if mode == "outside" else 800
        for x in (0, 8):
            image = texture[y:y + 400, x:x + 640]
            if area < 1.:
                k, h = int(320*np.sqrt(area)), int(200*np.sqrt(area))
                panel = np.full_like(image, 128)
                region = np.s_[200-h:200+h, 320-x-k:320-x+k]
                panel[region] = image[region]
                image = panel
            if mode == "dark" or (blackout and blackout[0] <= frame < blackout[1]):
                image = np.zeros_like(image)
            else:
                # Sensor noise is independent between the two exposures.
                noise = visual.integers(-3, 4, image.shape, dtype=np.int16)
                image = np.clip(image + noise, 0, 255).astype(np.uint8)
            stream.write(image.tobytes())


def run_vio(args, path, stream):
    stream.seek(0)
    run = subprocess.run([args.runner, path, args.model, "--threads", "3"],
                         stdin=stream, stdout=subprocess.PIPE, check=True)
    rows = np.loadtxt(io.BytesIO(run.stdout))
    valid = rows[rows[:, 3] == 1]
    dz = None
    if len(valid) and valid[0, 0] < 40 and valid[-1, 0] == len(rows) - 1:
        dz = valid[-1, 9] - valid[0, 9]
    lost = None if not len(valid) else len(rows) - int(valid[0, 0]) - len(valid)
    return [dz, len(valid), lost]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["case", "expected_m", "raw_z_m", "raw_valid", "raw_lost", "decision",
                  "height_m", "closure_mps", "relative_z_m", "relative_valid", "relative_lost"])
    cases = [("up", .8, 3), ("down", -.8, 3), ("long", 1., 5), ("slow", -.4, 2),
             ("bias", .8, 3), ("static", 0., 3), ("outside", .8, 3),
             ("unfinished", .8, 3), ("dark", .8, 3)]
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "rig.yaml"
        path.write_text(yaml.safe_dump(config()))
        for index, (mode, speed, coast) in enumerate(cases):
            with (path.parent / "sensor.packets").open("w+b") as stream, \
                    (path.parent / "relative.packets").open("w+b") as relative:
                generate(stream, speed, coast, mode, 1051 + index)
                stream.seek(0)
                result = estimate_ride(stream, width=640, height=400, relative_stream=relative)
                raw = run_vio(args, path, stream)
                adjusted = run_vio(args, path, relative) if result["accepted"] else [None] * 3
            expected = None
            if mode in ("up", "down", "long", "slow", "bias"):
                expected = round(speed * (coast + 1), 6)
            out.writerow([mode, expected, *raw, result.get("reason", "accepted"),
                          result["height_m"], result.get("closure_mps"), *adjusted])
            sys.stdout.flush()


if __name__ == "__main__":
    main()
