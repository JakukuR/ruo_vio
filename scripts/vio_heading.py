#!/usr/bin/env python3
"""Offline heading audit. Reference biases never enter the online estimator."""
import argparse
from pathlib import Path

import numpy as np

from vio_stage_analysis import integrate_raw, interpolate, quat, reference, rms, table, vec, write


def twist(rotation):
    """World-Z twist of estimated * reference^-1, invariant to quaternion sign."""
    q = rotation.as_quat()
    value = q[..., 3] + 1j * q[..., 2]
    if np.any(np.abs(value) < 1e-10):
        raise ValueError("Heading undefined at 180 degree tilt")
    return np.angle(value**2)


def wrap(angle):
    return np.angle(np.exp(1j * angle))


def decompose(raw, gt, start, end, bg, previous, anchor, imu, seed, solve, output):
    """Return additive signed radians for each complete keyframe interval.

    Replay the same raw samples twice at the same anchor, changing only gyro
    bias. The difference to the real prediction includes timing and filtering.
    """
    ok, _, q0, state = interpolate(gt, start)
    valid, _, q1, _ = interpolate(gt, end)
    if not np.all(ok & valid):
        raise ValueError("Missing reference endpoints")

    def replay(bias):
        mask, _, delta, _ = integrate_raw(raw, start, end, bias, state[:, 6:9])
        if not np.all(mask):
            raise ValueError("Unmatched raw IMU endpoints")
        return anchor * delta

    stages = [previous, anchor, replay(state[:, 3:6]), replay(bg), imu, seed, solve, output]
    angles = [twist(q * ref.inv()) for q, ref in zip(stages, [q0] * 2 + [q1] * 6)]
    names = ["revision", "reference_replay", "bias", "online_minus_raw", "seed", "solve", "publish"]
    return dict(zip(names, wrap(np.diff(angles, axis=0))))


def windows(ns, valid, segment, start, end, terms, seconds):
    """Sum only complete, non-overlapping intervals inside contiguous windows."""
    dt = np.diff(ns)
    if np.any(dt <= 0) or np.any(start >= end) or np.any(end[:-1] > start[1:]):
        raise ValueError("Expected increasing timestamps and disjoint intervals")
    breaks = (dt > 101e6) | (segment[1:] != segment[:-1]) | ~valid[1:] | ~valid[:-1]
    group = np.r_[0, np.cumsum(breaks)]
    i = np.arange(len(ns))
    j = np.searchsorted(ns, ns + seconds * 1e9 - 5e6).clip(0, len(ns) - 1)
    keep = valid & (group[i] == group[j]) & (abs(ns[j] - ns[i] - seconds * 1e9) < 5e6)
    i, j = i[keep], j[keep]
    left = np.searchsorted(start, i)
    right = np.maximum(left, np.searchsorted(end, j, side="right"))
    sums = {}
    for name, values in terms.items():
        prefix = np.r_[0., np.cumsum(values)]
        sums[name] = prefix[right] - prefix[left]
    return i, j, sums


def audit(frames, gt, raw):
    ns = frames["ns"]
    ok, _, q, _ = interpolate(gt, ns)
    valid = ok & (frames["valid"] == 1)
    segment = frames["segment"]
    a = np.searchsorted(ns, frames["anchor_ns"]).clip(0, len(ns) - 1)
    moving = (frames["kf"] == 1) & (frames["still"] == 0) & (frames["attempts"] > 0)
    matched = (ns[a] == frames["anchor_ns"]) & (ns[a] < ns) & (segment[a] == segment)
    end = np.flatnonzero(valid & valid[a] & moving & matched)
    if not len(end):
        raise ValueError("No complete moving keyframe intervals")
    start = a[end]
    out = quat(frames, "out_")
    terms = decompose(raw, gt, ns[start], ns[end], vec(frames, "abg_")[end], out[start],
                      *(quat(frames, k + "_")[end] for k in ("anchor", "imu", "seed", "solve")),
                      out[end])
    # Use published endpoint differences independently to check closure.
    heading = twist(out * q.inv())
    original = wrap(heading[end] - heading[start])
    error = np.max(np.abs(wrap(original - sum(terms.values()))))
    if error > 1e-8:
        raise ValueError("Inconsistent heading decomposition")
    terms["covered"] = original
    for seconds in (0.5, 5, 30):
        i, j, sums = windows(ns, valid, segment, start, end, terms, seconds)
        if not len(i):
            continue
        sums["output"] = wrap(heading[j] - heading[i])
        sums["other"] = wrap(sums["output"] - sums["covered"])
        sums["prediction"] = sums["reference_replay"] + sums["bias"] + sums["online_minus_raw"]
        yield dict(seconds=seconds, windows=len(i), intervals=len(end), closure_rad=error,
                   **{name + "_deg": np.rad2deg(rms(x)) for name, x in sums.items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--refs", type=Path, required=True, help="EuRoC root with SEQUENCE/mav0")
    ap.add_argument("--frames", required=True, help="Trace filename with {seq} placeholder")
    ap.add_argument("--sequences", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rows = []
    for seq in args.sequences:
        frames = table(Path(args.frames.format(seq=seq)))
        raw = np.loadtxt(args.refs / seq / "mav0/imu0/data.csv", delimiter=",")
        for row in audit(frames, reference(args.refs, seq), raw):
            rows.append(dict(sequence=seq, **row))
    if not rows:
        ap.error("No contiguous windows")
    write(args.out, rows)


if __name__ == "__main__":
    main()
