#!/usr/bin/env python3
"""Replay frozen one-change VIO experiments. This script never reads a reference trajectory."""
import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
SWITCHES = {
    "base": None,
    "off": None,
    "probe": None,
    "coupled": "coupled_static_prior",
    "integrated": "integrated_velocity_floor",
    "midpoint": "midpoint_covariance",
    "bounds": "interpolate_boundaries",
    "bearing": "optimize_host_bearing",
    "qr": "conditional_marginalization",
    "refresh": "refresh_stationary_anchor",
    "subpx": "symmetric_patch_refinement",
}
MODES = {
    "normal": [],
    "timing": [],
    "light": ["--light-stress"],
    "black": ["--blackout-range", "800", "820"],
}


def configuration(variant):
    text = (ROOT / "config/euroc_hf_direct.yaml").read_text()
    switch = SWITCHES[variant]
    if not switch:
        return text
    # Preserve the frozen rig and every other setting byte for byte.
    marker = "  mode: hf_direct\n" if variant == "subpx" else "  inverse_depth: true\n"
    if variant in ("integrated", "midpoint", "bounds"):
        marker = "imu:\n"
    if text.count(marker) != 1 or switch + ":" in text:
        raise ValueError("Baseline changed, check switches before running")
    return text.replace(marker, marker + f"  {switch}: true\n")


def resample_imu(source, destination):
    """Synthetic sampling-phase stress. Resample both time and IMU values."""
    with source.open() as src, destination.open("x") as dst:
        dst.write(next(src))
        last = None
        for line in src:
            fields = line.strip().split(",")
            stamp = int(fields[0])
            data = list(map(float, fields[1:]))
            if len(data) != 6 or (last is not None and stamp <= last):
                raise ValueError("Expected increasing EuRoC IMU timestamps and six channels")
            if last is not None:
                mid = [(a + b) / 2 for a, b in zip(previous, data)]
                print((last + stamp) // 2, *mid, sep=",", file=dst)
            last, previous = stamp, data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sequences", type=Path, nargs="+", help="EuRoC sequence folders containing mav0"
    )
    parser.add_argument("--runner", type=Path, default=ROOT / "build/r680_vio_euroc_runner")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New results directory")
    parser.add_argument(
        "--variants",
        choices=SWITCHES,
        nargs="+",
        default=["base", "bearing", "qr", "refresh", "subpx"],
    )
    parser.add_argument(
        "--modes", choices=MODES, nargs="+", default=["normal", "timing", "light", "black"]
    )
    parser.add_argument(
        "--half-step-imu",
        action="store_true",
        help="Interpolate adjacent IMU samples onto interval midpoints",
    )
    parser.add_argument(
        "--buffer-imu-end",
        action="store_true",
        help="Offline only, supply a right IMU bracket after exposure",
    )
    args = parser.parse_args()
    if len(set(p.name for p in args.sequences)) != len(args.sequences):
        parser.error("Sequence names must be unique")
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    for variant in args.variants:
        config = out / (variant + ".yaml")
        config.write_text(configuration(variant))
        for source in args.sequences:
            with TemporaryDirectory(dir=out) as sensors:
                for stream in ("imu0", "cam0", "cam1"):
                    target = (source / "mav0" / stream).resolve(strict=True)
                    destination = Path(sensors) / stream
                    if args.half_step_imu and stream == "imu0":
                        destination.mkdir()
                        resample_imu(target / "data.csv", destination / "data.csv")
                    else:
                        destination.symlink_to(target, target_is_directory=True)
                for mode in args.modes:
                    prefix = out / f"{variant}-{source.name}-{mode}"
                    print(prefix.name, flush=True)
                    cmd = [
                        args.runner.resolve(),
                        config,
                        sensors,
                        prefix.with_suffix(".tum"),
                        "--rng-seed",
                        "42",
                        "--hfnet-model",
                        args.model,
                        *MODES[mode],
                    ]
                    if args.buffer_imu_end:
                        cmd.append("--buffer-imu-end")
                    if mode == "timing":
                        cmd.extend(["--out-kf-motion", prefix.with_suffix(".motion.csv")])
                    if variant == "off":
                        cmd.extend(["--edge-mode", "off"])
                    if variant == "probe" and mode == "normal":
                        cmd.append("--probe-factors")
                    if mode == "normal":
                        cmd += ["--stage-trace", prefix]
                    with prefix.with_suffix(".log").open("x") as log:
                        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == "__main__":
    main()
