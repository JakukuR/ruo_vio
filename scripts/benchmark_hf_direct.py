#!/usr/bin/env python3
"""Replay EuRoC with fixed settings, retaining each raw log and TUM trajectory."""
import argparse
import csv
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["valid", "lost", "init_s", "recoveries", "reloc_successes", "inertial_restarts",
          "segments", "hfnet_inferences", "hfnet_failures", "avg_frame_ms", "frame_p50_ms",
          "frame_p99_ms", "gyro_repairs", "accel_repairs", "notch_samples",
          "imu_timing_resets", "motion_rejections", "vibration_samples", "gyro_variance_mean",
          "accel_variance_mean", "local_map_frames", "local_map_matches", "avg_track_len",
          "stereo_epi_px", "rotation_rmse_deg"]


def relative_motion(tum, gt_csv):
    """Relative translation and rotation errors in the starting IMU frame over 0.5 s."""
    est = np.loadtxt(tum, ndmin=2)
    gt = np.loadtxt(gt_csv, delimiter=",", usecols=range(8))
    gt[:, 0] *= 1e-9
    idx = np.searchsorted(gt[:, 0], est[:, 0]).clip(1, len(gt)-1)
    prev = idx - 1
    idx = np.where(abs(gt[prev, 0] - est[:, 0]) <= abs(gt[idx, 0] - est[:, 0]), prev, idx)
    mask = abs(gt[idx, 0] - est[:, 0]) <= .003
    est, gt = est[mask], gt[idx[mask]]
    i = np.flatnonzero(abs(est[10:, 0] - est[:-10, 0] - .5) < 1e-4)
    if not i.size:
        return {}
    j = i + 10

    def delta(data, columns):
        q = data[i][:, columns]
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        v = data[j, 1:4] - data[i, 1:4]
        xyz, w = q[:, :3], q[:, 3:]
        return v + 2 * np.cross(xyz, np.cross(xyz, v) - w * v)

    errs = np.linalg.norm(delta(est, [4, 5, 6, 7]) - delta(gt, [5, 6, 7, 4]), axis=1)

    def relative_quaternion(data, columns):
        # q_i^{-1} * q_j in xyzw order, invariant to global alignment.
        q = data[:, columns]
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        u, v = q[i, :3], q[j, :3]
        a, b = q[i, 3:], q[j, 3:]
        xyz = a * v - b * u - np.cross(u, v)
        return np.hstack((xyz, a * b + np.sum(u * v, axis=1, keepdims=True)))

    ref = relative_quaternion(gt, [5, 6, 7, 4])
    pred = relative_quaternion(est, [4, 5, 6, 7])
    cosine = np.abs(np.sum(pred * ref, axis=1)).clip(0., 1.)
    angles = np.rad2deg(2 * np.arccos(cosine))
    return {"rotation_rmse_deg": round(np.sqrt(np.mean(angles**2)), 5),
            "pairs": len(i), "rpe_median_mm": round(1000 * np.median(errs), 3),
            "rpe_rmse_mm": round(1000 * np.sqrt(np.mean(errs**2)), 3)}


def metrics(log):
    line = next(s for s in log.splitlines() if s.startswith("Processed "))
    summary = dict(pair.split("=", 1) for pair in line.split(", ")[1:] if "=" in pair)
    values = {field: summary.get(field, "") for field in FIELDS}
    values["frames"] = line.split()[1]
    values["matched"] = re.search(r"Matched poses\s*:\s*(\d+)", log)[1]
    # Rigid alignment across unrelated odometry segments has no physical meaning.
    values["ate_m"] = (re.search(r"ATE RMSE\s*:\s*([\d.]+)", log)[1]
                       if values["segments"] == "1" else "")
    return values


def replay(exe, config, root, prefix, flags):
    tum = prefix.with_suffix(".tum")
    with prefix.with_suffix(".log").open("w") as log:
        subprocess.run([exe, config, root, tum, "--rng-seed", "42", *flags],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
        subprocess.run([sys.executable, ROOT / "scripts/eval_euroc_ate.py", tum,
                        root / "state_groundtruth_estimate0/data.csv"], stdout=log, check=True)
    result = metrics(prefix.with_suffix(".log").read_text())
    if result["segments"] == "1":
        result.update(relative_motion(tum, root / "state_groundtruth_estimate0/data.csv"))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path, help="local HF-Net ONNX")
    p.add_argument("out", type=Path)
    p.add_argument("sequences", type=Path, nargs="+", help="one or more .../sequence/mav0 paths")
    p.add_argument("--runner", type=Path, default=ROOT / "build/r680_vio_euroc_runner")
    p.add_argument("--config", type=Path, default=ROOT / "config/euroc_hf_direct.yaml",
                   help="HF direct profile to evaluate")
    p.add_argument("--reference-direct", nargs=2, type=Path, metavar=("RUNNER", "CONFIG"),
                   help="compare with a previous hf_direct build using the same local model")
    p.add_argument("--baseline", type=Path, help="runner built at bfaef44")
    p.add_argument("--full-model", type=Path, help="original HF-Net for --baseline")
    p.add_argument("--stress", action="store_true", help="also test lighting and blackout on V1_03")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    variants = [("hf_direct", args.runner.resolve(), args.config.resolve(),
                 ["--hfnet-model", args.model])]
    if args.reference_direct:
        runner, reference_config = args.reference_direct
        variants.append(("reference_direct", runner.resolve(), reference_config,
                         ["--hfnet-model", args.model]))
    if args.baseline:
        if not args.full_model:
            p.error("provide --full-model with --baseline")
        old = (ROOT / "config/euroc_hybrid_default.yaml").read_text()
        old = old.replace("mode: hybrid", "mode: klt").replace("enable_hybrid_frontend: true",
                                                              "enable_hybrid_frontend: false")
        config = args.out / "baseline.yaml"
        config.write_text(old)
        variants.extend([("hfnet", args.baseline.resolve(), config,
                          ["--frontend", "hfnet", "--hfnet-model", args.full_model]),
                         ("klt", args.baseline.resolve(), config, [])])
    with (args.out / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, ["sequence", "case", "frontend", "frames", "matched",
                                         "ate_m", "pairs", "rpe_median_mm", "rpe_rmse_mm", *FIELDS])
        writer.writeheader()
        seen = set()
        for root in args.sequences:
            name = root.resolve().parent.name
            cases = {"normal": []}
            # make_vio_stress links the original ground truth into each case.
            gt = root / "state_groundtruth_estimate0"
            if name in {"dynamic", "spikes", "vibration", "combined"} and gt.is_symlink():
                cases = {name: []}
                name = gt.resolve().parents[1].name
            elif args.stress and name == "V1_03_difficult":
                cases.update(light=["--light-stress"], blackout=["--blackout-range", "800", "820"])
            for case, extra in cases.items():
                for mode, exe, cfg, flags in variants:
                    prefix = args.out / f"{name}-{case}-{mode}"
                    if prefix in seen:
                        p.error(f"duplicate result name {prefix.name}, use separate output directories")
                    seen.add(prefix)
                    result = replay(exe, cfg, root, prefix, flags + extra)
                    writer.writerow(dict(sequence=name, case=case, frontend=mode, **result))
                    stream.flush()
                    print(prefix.name, result, flush=True)


if __name__ == "__main__":
    main()
