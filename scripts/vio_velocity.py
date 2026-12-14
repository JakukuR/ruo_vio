#!/usr/bin/env python3
"""Velocity error and signed scale effects in fixed-input VIO re-solves."""
import argparse
from pathlib import Path

import numpy as np
from vio_factor_analysis import Replay, magnitude
from vio_stage_analysis import quat, reference, rms, vec, write, segments


def velocity_metrics(error, truth):
    """Best common multiplicative speed error. No correction is applied."""
    energy = np.sum(truth ** 2)
    coefficient = np.sum(error * truth) / energy if energy > 0 else 0.0
    return dict(
        rms_mm_s=magnitude(error),
        along_mm_m=1000 * coefficient if energy > 0 else np.nan,
        horizontal_mm_s=magnitude(error[:, :2]),
        vertical_mm_s=1000 * rms(error[:, 2]),
        orthogonal_mm_s=magnitude(error - coefficient * truth),
    )


def block_effect(ns, before, after):
    """Use elapsed time, not keyframe count, to distinguish sustained gains."""
    bins = np.unique((ns - ns[0]) // 5_000_000_000, return_inverse=True)[1]
    diff = np.sum((after - before) * (after + before), axis=1)
    change = np.bincount(bins, weights=diff) / np.bincount(bins)
    return dict(
        delta_mm_s=magnitude(after) - magnitude(before),
        effect_mm_s=magnitude(after - before),
        blocks=len(change),
        improved=int(np.sum(change < 0)),
        median_mse=1e6 * np.median(change),
    )


def velocity_chord(gt, start, end):
    """Integrate piecewise linear reference velocity over exact exposure bounds."""
    t = (gt[:, 0] - gt[0, 0]) * 1.0e-9
    v = gt[:, 8:11]
    if len(t) < 2 or np.any(np.diff(t) <= 0) or np.any(end <= start):
        raise ValueError("Expected increasing times")
    if np.any(start < gt[0, 0]) or np.any(end > gt[-1, 0]):
        raise ValueError("Reference does not cover the interval")
    step = np.diff(t)[:, None]
    area = np.vstack([np.zeros(3), np.cumsum(0.5 * (v[:-1] + v[1:]) * step, axis=0)])

    def at(ns):
        u = (ns - gt[0, 0]) * 1.0e-9
        k = np.searchsorted(t, u, side="right").clip(1, len(t) - 1) - 1
        dt = (u - t[k])[:, None]
        return area[k] + dt * (v[k] + 0.5 * dt / step[k] * (v[k + 1] - v[k]))

    return at(end) - at(start)


def raw_reference(gt):
    """Audit adjacent rows independently of any estimated trajectory."""
    if (
        len(gt) < 2
        or gt.shape[1] < 11
        or not np.all(np.isfinite(gt[:, :11]))
        or np.any(np.diff(gt[:, 0]) <= 0)
    ):
        raise ValueError("Expected ordered finite position and velocity samples")
    delta = np.diff(gt[:, 0])[:, None] * 1e-9
    raw = 0.5 * delta * (gt[1:, 8:11] + gt[:-1, 8:11]) - np.diff(gt[:, 1:4], axis=0)
    error = np.linalg.norm(raw, axis=1) * 1000
    k = np.argmax(error)
    return dict(
        pairs=len(error),
        median_mm=np.median(error),
        p95_mm=np.percentile(error, 95),
        delta_ms=delta[k, 0] * 1000,
        raw_start_ns=int(gt[k, 0]),
        raw_end_ns=int(gt[k + 1, 0]),
        raw_peak_mm=error[k],
    )


def reference_check(gt, start, end, chord):
    """Raw adjacent rows and actual keyframe intervals, with no outlier removal."""
    gap = np.linalg.norm(velocity_chord(gt, start, end) - chord, axis=1) * 1000
    energy = gap @ gap
    worst = np.argmax(gap)
    return dict(
        **raw_reference(gt),
        interval_count=len(gap),
        interval_median_mm=np.median(gap),
        interval_p95_mm=np.percentile(gap, 95),
        interval_peak_mm=gap[worst],
        interval_start_ns=int(start[worst]),
        interval_end_ns=int(end[worst]),
        interval_peak_fraction=gap[worst] ** 2 / energy if energy else 0.0,
    )


def closure(run, gt, solutions):
    """Compare simultaneous displacement and velocity errors in the revised anchor frame."""
    i = np.array(list(run.index.values()))
    j = run.anchor[i]
    start, end = run.f["ns"][j], run.f["ns"][i]
    dt = (end - start)[:, None] * 1.0e-9
    chord = run.p[i] - run.p[j]
    integral = velocity_chord(gt, start, end)
    ref_trapezoid = 0.5 * dt * (run.state[i, :3] + run.state[j, :3])
    for name, trial, _, ix in solutions:
        # Change both velocities to the same frame. A turn during the
        # interval must not introduce a second alignment at its endpoint.
        a = run.q[j[ix]] * trial["anchor_rot"].inv()
        displacement = a.apply(trial["solved"] - trial["anchor_pos"]) - chord[ix]
        expected = 0.5 * dt[ix] * (trial["revised"] + trial["in_anchor"])
        for label, axes in (("horizontal", slice(0, 2)), ("vertical", slice(2, 3))):
            x, y = expected[:, axes], displacement[:, axes]
            gap = (integral - chord)[ix, axes]
            norm = np.linalg.norm(x) * np.linalg.norm(y)
            yield dict(
                trial=name,
                axes=label,
                count=len(ix),
                reference_gap_mm=magnitude(gap),
                reference_trapezoid_mm=magnitude((ref_trapezoid - integral)[ix, axes]),
                displacement_mm=magnitude(y),
                velocity_term_mm=magnitude(x),
                remainder_mm=magnitude(y - x),
                integral_remainder_mm=magnitude(y - x - gap),
                cosine=np.sum(x * y) / norm if norm else np.nan,
            )


def trials(run, solutions):
    for name, trial, control, ix in solutions:
        i = trial["i"]
        end = trial["final"]
        before = control["final"][ix]
        yield dict(
            trial=name,
            count=len(i),
            no_step=int(sum(trial["accepted"] == 0)),
            **velocity_metrics(end, run.state[i, :3]),
            **block_effect(run.f["ns"][i], before, end),
            revised_mm_s=magnitude(trial["revised"]),
            revised_delta_mm_s=magnitude(trial["revised"]) - magnitude(control["revised"][ix]),
            position_delta_mm=magnitude(trial["position"]) - magnitude(control["position"][ix]),
            rotation_delta_mrad=magnitude(trial["rotation"]) - magnitude(control["rotation"][ix]),
        )


def compare(ref, other):
    common = sorted(ref.index.keys() & other.index.keys())
    if not common:
        raise ValueError("No matching keyframe intervals")
    baseline = None
    for run in (ref, other):
        i = np.array([run.index[pair] for pair in common])
        j = run.anchor[i]
        f = run.f
        if np.any(f["segment"][i] != ref.f["segment"][np.array([ref.index[p] for p in common])]):
            raise ValueError("Mismatched trajectory segments")
        velocity = vec(f, "v_")[i]
        truth = run.state[i, :3]
        e = (run.q[i] * quat(f, "out_")[i].inv()).apply(velocity) - truth
        if baseline is None:
            baseline = e
        prev = (run.q[j] * quat(f, "anchor_")[i].inv()).apply(vec(f, "av_")[i]) - run.state[j, :3]
        row = run.compare(common, run.base.name.split("-")[0])
        row["pose_along_mm_m"] = row.pop("along_mm_m")
        yield dict(
            available=len(run.index),
            **row,
            **velocity_metrics(e, truth),
            **block_effect(f["ns"][i], baseline, e),
            before_mm_s=magnitude(prev),
            interior=int(np.sum(f["marg"] > 0)),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refs", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--runs", type=Path)
    mode.add_argument("--reference-only", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--base", default="probe")
    parser.add_argument("--compare", nargs="*", default=[])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.reference_only:
        if args.compare:
            parser.error("--compare requires --runs")
        rows = [
            dict(sequence=f.name, **raw_reference(reference(args.refs, f.name)))
            for f in sorted(args.refs.iterdir())
            if (f / "mav0/state_groundtruth_estimate0/data.csv").is_file()
        ]
        if not rows:
            parser.error("No reference files found")
        write(args.output / "raw_reference.csv", rows)
        return
    effects, paired, windows, chords = [], [], [], []
    checks = []
    for file in sorted(args.runs.glob(f"{args.base}-*-normal.frames.csv")):
        seq = file.name.split("-")[1]
        gt = reference(args.refs, seq)
        ref = Replay(args.runs / f"{args.base}-{seq}-normal", gt)
        if not args.compare:
            i = np.array(list(ref.index.values()))
            if not len(i):
                raise ValueError(f"No valid intervals in {seq}")
            j = ref.anchor[i]
            checks.append(
                dict(
                    sequence=seq,
                    **reference_check(gt, ref.f["ns"][j], ref.f["ns"][i], ref.p[i] - ref.p[j]),
                )
            )
            solutions = list(ref.probe_solutions())
            chords.extend(dict(sequence=seq, **r) for r in closure(ref, gt, solutions))
            effects.extend(dict(sequence=seq, **r) for r in trials(ref, solutions))
        for label in [args.base, *args.compare]:
            run = ref if label == args.base else Replay(args.runs / f"{label}-{seq}-normal", gt)
            valid = run.f["valid"] == 1
            if np.unique(run.f["segment"][valid]).size != 1:
                raise ValueError("Cannot aggregate across trajectory segments")
            if run is not ref:
                paired.extend(dict(sequence=seq, candidate=label, **r) for r in compare(ref, run))
            for row in segments(np.loadtxt(run.base.with_suffix(".tum")), gt):
                windows.append(dict(sequence=seq, variant=label, **row))
        print(seq, len(ref.index), flush=True)
    if not windows:
        parser.error("No matching traces")
    write(args.output / "windows.csv", windows)
    if effects:
        write(args.output / "reference.csv", checks)
        write(args.output / "closure.csv", chords)
        write(args.output / "effects.csv", effects)
    if paired:
        write(args.output / "paired.csv", paired)


if __name__ == "__main__":
    main()
