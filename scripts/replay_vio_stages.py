#!/usr/bin/env python3
"""Replay frozen one-change VIO experiments. This script never reads a reference trajectory."""
import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
SWITCHES = {
    "base": None,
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
    if text.count(marker) != 1 or switch + ":" in text:
        raise ValueError("Baseline changed, check switches before running")
    return text.replace(marker, marker + f"  {switch}: true\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequences", type=Path, nargs="+", help="EuRoC sequence folders containing mav0")
    parser.add_argument("--runner", type=Path, default=ROOT / "build/r680_vio_euroc_runner")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New results directory")
    parser.add_argument("--variants", choices=SWITCHES, nargs="+", default=list(SWITCHES))
    parser.add_argument(
        "--modes", choices=MODES, nargs="+", default=["normal", "timing", "light", "black"]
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
                    (Path(sensors) / stream).symlink_to(target, target_is_directory=True)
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
                    if mode == "normal":
                        cmd += ["--stage-trace", prefix]
                    with prefix.with_suffix(".log").open("x") as log:
                        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == "__main__":
    main()
