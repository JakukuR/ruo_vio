#!/usr/bin/env python3
"""Offline velocity propagation audit. No reference state enters the VIO runner."""
import argparse
from pathlib import Path

import numpy as np
from vio_stage_analysis import (
    integrate_raw,
    interpolate,
    norm,
    quat,
    reference,
    rms,
    table,
    vec,
    write,
)


def decompose(raw, gt, start, end, rotation, velocity, bg, ba, predicted=None):
    """Return signed velocity errors (m/s) in the reference frame at the start.

    Both bias substitutions are evaluated in both orders. The cross term is
    split equally, so the vector sum is exact for nonlinear rotations too.
    """
    ok, _, q, s = interpolate(gt, start)
    valid, _, _, target = interpolate(gt, end)
    if not np.all(ok & valid):
        raise ValueError("Missing reference endpoints")
    align = q * rotation.inv()
    dt = (end - start)[:, None] * 1e-9
    g = np.array([0.0, 0.0, -9.81])
    initial = align.apply(velocity) - s[:, :3]
    gravity = (align.apply(g) - g) * dt

    def delta(w, a):
        matched, _, _, dv = integrate_raw(raw, start, end, w, a)
        if not matched.all():
            raise ValueError("IMU samples must coincide with both endpoints")
        return q.apply(dv)

    u = delta(bg, ba)
    wa = delta(s[:, 3:6], ba)
    ga = delta(bg, s[:, 6:9])
    ref = delta(s[:, 3:6], s[:, 6:9])
    # Replay the very same accelerations with the reference attitude path.
    # Evaluate the reference bias at each sample as a separate substitution.
    t = raw[:, 0]
    left, right = [np.searchsorted(t, x - 999) for x in (start, end)]
    covered, _, path, truth = interpolate(gt, t)
    if not np.all(covered[left] & covered[right]):
        raise ValueError("Reference path does not span IMU interval")
    h = np.diff(t)[:, None] * 1e-9

    def trapezoid(samples):
        step = 0.5 * (samples[:-1] + samples[1:]) * h
        prefix = np.vstack([np.zeros((1, 3)), np.cumsum(step, axis=0)])
        return prefix[right] - prefix[left]

    measured = trapezoid(path.apply(raw[:, 4:7]))
    fixed_bias = np.stack([trapezoid(path.apply(axis)) for axis in np.eye(3)], axis=2)
    fixed = measured - np.einsum("nij,nj->ni", fixed_bias, s[:, 6:9])
    tracked = measured - trapezoid(path.apply(truth[:, 6:9]))
    terms = dict(
        initial=initial,
        gravity=gravity,
        accel_bias=0.5 * ((u - ga) + (wa - ref)),
        gyro_bias=0.5 * ((u - wa) + (ga - ref)),
        turn_residual=ref - fixed,
        bias_evolution=fixed - tracked,
        force_residual=tracked + g * dt - (target[:, :3] - s[:, :3]),
    )
    raw_error = align.apply(velocity) + align.apply(g) * dt + u - target[:, :3]
    total = raw_error if predicted is None else align.apply(predicted) - target[:, :3]
    if predicted is not None:
        terms["online_minus_raw"] = total - raw_error
    if not np.allclose(sum(terms.values()), total, atol=1e-10, rtol=0):
        raise ValueError("Velocity error decomposition does not close")
    # A diagnostic, not an additive term. Recover one-at-a-time interventions
    # without splitting the gyro/accelerometer interaction between them.
    return dict(**terms, total=total, interaction_half=0.5 * ((u - ga) - (wa - ref)))


def summarize(terms):
    def mag(x):
        return 1e3 * rms(norm(x))

    row = {k: mag(v) for k, v in terms.items()}
    gravity = terms["gravity"]
    ba = terms["accel_bias"]
    total = terms["total"]
    carry = terms["initial"]
    dv = total - carry
    raw = dv - terms.get("online_minus_raw", 0.0)
    ba_only = ba + terms["interaction_half"]
    bg_only = terms["gyro_bias"] + terms["interaction_half"]
    row.update(
        delta=mag(dv),
        tilt_plus_ba=mag(gravity + ba),
        tilt_ba_cos=np.sum(gravity * ba) / max(1e-30, np.linalg.norm(gravity) * np.linalg.norm(ba)),
        raw_delta=mag(raw),
        ref_gravity=mag(raw - gravity),
        ref_ba=mag(raw - ba_only),
        ref_bg=mag(raw - bg_only),
        ref_gravity_ba=mag(raw - gravity - ba_only),
        ref_gravity_ba_bg=mag(raw - gravity - ba - terms["gyro_bias"]),
        added_mse=mag(total) ** 2 - mag(carry) ** 2,
        delta_p95=np.percentile(norm(dv), 95) * 1e3,
    )
    # Signed, additive projections. Sum equals the full squared endpoint error.
    for k, x in terms.items():
        if k not in ("total", "interaction_half"):
            row[k + "_projection"] = 1e6 * np.mean(np.sum(x * total, axis=1))
    return row


def intervals(f, gt):
    t = f["ns"]
    j = np.searchsorted(t, f["anchor_ns"]).clip(0, len(t) - 1)
    good = (t >= gt[0, 0]) & (t <= gt[-1, 0]) & (f["valid"] == 1)
    valid = good & good[j] & (t[j] == f["anchor_ns"]) & (t > t[j])
    valid &= (f["segment"] == f["segment"][j]) & (f["attempts"] > 0)
    i = np.flatnonzero(valid & (f["kf"] == 1) & (f["still"] == 0))
    if not len(i) or np.any(np.diff(t) <= 0) or np.any(j[i[1:]] < i[:-1]):
        raise ValueError("Expected ordered, disjoint moving intervals")
    return i


def revised_anchor(current_rotation, current_velocity, relative_rotation, delta_previous):
    """Recover the previous state at the current solve, without any reference data."""
    previous = current_rotation * relative_rotation.inv()
    return previous, current_velocity - previous.apply(delta_previous)


def anchor_errors(file, gt, motion_path):
    f = table(file)
    m = table(motion_path)
    i = intervals(f, gt)
    j = np.searchsorted(f["ns"], f["anchor_ns"][i])
    k = np.searchsorted(m["ns"], f["ns"][i])
    if (
        np.any(k >= len(m["ns"]))
        or np.any(np.diff(m["ns"]) <= 0)
        or not np.array_equal(m["ns"][k], f["ns"][i])
        or not np.array_equal(m["previous_ns"][k], f["ns"][j])
        or not np.array_equal(m["segment"][k], f["segment"][i])
    ):
        raise ValueError("Keyframe motion and trace timestamps differ")
    q0, v0 = revised_anchor(quat(f, "out_")[i], vec(f, "v_")[i], quat(m, "")[k], vec(m, "dv")[k])
    _, _, q, s = interpolate(gt, f["ns"][j])
    lag = (f["ns"][i] - f["ns"][j]) * 1e-6
    row = dict(count=len(i), lag_ms=np.median(lag), lag_p95_ms=np.percentile(lag, 95))
    for name, orientation, speed in [
        ("published", quat(f, "out_")[j], vec(f, "v_")[j]),
        ("before", quat(f, "anchor_")[i], vec(f, "av_")[i]),
        ("after", q0, v0),
    ]:
        x = (q * orientation.inv()).apply(speed) - s[:, :3]
        row[name] = 1e3 * rms(norm(x))
        row[name + "_xy"] = 1e3 * rms(norm(x[:, :2]))
        row[name + "_z"] = 1e3 * rms(x[:, 2])
    return row


def prediction_errors(f, gt, i):
    """Endpoint velocity and delta velocity use the same fixed start orientation."""
    a, _, q0, v0 = interpolate(gt, f["anchor_ns"][i])
    b, _, q1, v1 = interpolate(gt, f["ns"][i])
    if not (a & b).all():
        raise ValueError("Missing reference endpoints")
    align = q0 * quat(f, "anchor_")[i].inv()
    start = align.apply(vec(f, "av_")[i]) - v0[:, :3]
    end = align.apply(vec(f, "pred_v_")[i]) - v1[:, :3]
    rotation = align * quat(f, "imu_")[i] * q1.inv()
    return dict(
        start_mm_s=1000 * rms(norm(start)),
        delta_mm_s=1000 * rms(norm(end - start)),
        end_mm_s=1000 * rms(norm(end)),
        rotation_mrad=1000 * rms(rotation.magnitude()),
    )


def paired_predictions(path, other, gt):
    frames = [table(p) for p in (path, other)]
    pairs = [{(f["anchor_ns"][k], f["ns"][k]): k for k in intervals(f, gt)} for f in frames]
    matching = sorted(pairs[0].keys() & pairs[1].keys())
    if not matching:
        raise ValueError("No common moving keyframe intervals")
    for f, lookup in zip(frames, pairs):
        i = np.array([lookup[k] for k in matching])
        ok, _, q, state = interpolate(gt, f["ns"][i])
        speed = (q * quat(f, "out_")[i].inv()).apply(vec(f, "v_")[i]) - state[:, :3]
        yield dict(
            available=len(lookup),
            count=len(i),
            solved_mm_s=1e3 * rms(norm(speed)),
            **prediction_errors(f, gt, i),
        )


def analyze(file, refs, horizons):
    seq = file.name.split("-")[1]
    f = table(file)
    gt = reference(refs, seq)
    raw = np.loadtxt(refs / seq / "mav0/imu0/data.csv", delimiter=",")
    indices = intervals(f, gt)
    for ms in [0, *horizons]:
        i = indices
        if ms:
            # All horizon experiments share exactly the same starting states.
            limit = min(gt[-1, 0], raw[-1, 0]) - max(horizons) * 1e6
            i = i[f["anchor_ns"][i] <= limit]
        start = f["anchor_ns"][i]
        end = start + ms * 1e6 if ms else f["ns"][i]
        terms = decompose(
            raw,
            gt,
            start,
            end,
            quat(f, "anchor_")[i],
            vec(f, "av_")[i],
            vec(f, "abg_")[i],
            vec(f, "aba_")[i],
            None if ms else vec(f, "pred_v_")[i],
        )
        row = dict(sequence=seq, horizon_ms=ms, count=len(i), **summarize(terms))
        yield row, start, end, terms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refs", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", default="probe")
    parser.add_argument("--horizons", type=int, nargs="*", default=[50, 250, 1000, 3000])
    parser.add_argument("--compare", help="Compare two trace variants without raw integration")
    parser.add_argument("--comparison-runs", type=Path, help="Directory of the second replay")
    parser.add_argument("--motion-variant", help="Audit revised speeds from timing.motion.csv")
    args = parser.parse_args()
    if args.compare and args.motion_variant:
        parser.error("Use either --compare or --motion-variant")
    if any(t <= 0 for t in args.horizons):
        parser.error("Horizons must be positive milliseconds")
    args.output.mkdir(parents=True, exist_ok=True)
    online, replay, paired = [], [], []
    for path in sorted(args.runs.glob(args.variant + "-*-normal.frames.csv")):
        seq = path.name.split("-")[1]
        if args.motion_variant:
            other = (
                args.comparison_runs or args.runs
            ) / f"{args.motion_variant}-{seq}-timing.motion.csv"
            row = anchor_errors(path, reference(args.refs, seq), other)
            paired.append(dict(sequence=seq, **row))
            continue
        if args.compare:
            other = (args.comparison_runs or args.runs) / f"{args.compare}-{seq}-normal.frames.csv"
            rows = paired_predictions(path, other, reference(args.refs, seq))
            for label, row in zip(("before", "after"), rows):
                paired.append(dict(sequence=seq, version=label, **row))
            continue
        for row, start, end, terms in analyze(path, args.refs, args.horizons):
            ms, seq = row["horizon_ms"], row["sequence"]
            (replay if ms else online).append(row)
            np.savez_compressed(args.output / f"{seq}-{ms}.npz", start=start, end=end, **terms)
            print(seq, ms, row["count"], round(row["total"], 3), flush=True)
    if paired:
        write(args.output / ("anchor.csv" if args.motion_variant else "predictions.csv"), paired)
        return
    if not online:
        parser.error("Missing trace files")
    write(args.output / "online.csv", online)
    if replay:
        write(args.output / "horizons.csv", replay)


if __name__ == "__main__":
    main()
