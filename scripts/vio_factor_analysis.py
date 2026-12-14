#!/usr/bin/env python3
"""Compare simultaneous keyframe endpoints and frozen-input LM trials.
Raw CSVs are written by --stage-trace and optionally --probe-factors.
"""
import argparse
from pathlib import Path

import numpy as np
from vio_stage_analysis import interpolate, norm, quat, reference, rms, runtime, segments, table, vec, write


def magnitude(x):
    return 1000 * rms(norm(x))


def velocity_terms(start, predicted, old_anchor, new_anchor, final):
    """Exact decomposition in a single fixed coordinate system."""
    carry = new_anchor - old_anchor
    incremental = final - predicted - carry
    return predicted - start, carry, incremental


def trial_tables(path):
    # Only the trial identifier is nonnumeric. Group rows without rounding
    # timestamps to whole seconds or losing ties across alternatives.
    data = np.atleast_1d(np.genfromtxt(path, names=True, delimiter=",", dtype=None, encoding="utf8"))
    for name in np.unique(data["trial"]):
        entries = data[data["trial"] == name]
        yield name, {k: entries[k].astype(float) for k in entries.dtype.names if k != "trial"}


class Replay:
    def __init__(self, base, gt):
        self.base = base
        f = self.f = table(base.with_suffix(".frames.csv"))
        h = self.h = table(base.with_suffix(".history.csv"))
        ns = f["ns"]
        if np.any(np.diff(ns) <= 0):
            raise ValueError("Expected strictly increasing trace times")
        ok, self.p, self.q, self.state = interpolate(gt, ns)
        a = self.anchor = np.searchsorted(ns, f["anchor_ns"]).clip(0, len(ns) - 1)
        valid = ok & ok[a] & (f["kf"] == 1) & (f["still"] == 0) & (f["attempts"] > 0)
        valid &= (f["valid"] == 1) & (f["valid"][a] == 1) & (f["segment"] == f["segment"][a])
        valid &= (f["anchor_ns"] == ns[a]) & (ns > ns[a])
        self.index = {(ns[a[i]], ns[i]): i for i in np.flatnonzero(valid)}
        self.hist = np.searchsorted(h["ns"], ns, side="right") - 1
        i = np.flatnonzero(valid)
        if not np.all((h["knot_ns"][self.hist[i]] == ns[a[i]]) & (h["ns"][self.hist[i]] == ns[i])):
            raise ValueError("Missing previous knot at solve time")

    def compare(self, pairs, variant):
        f, h, p, q, state = self.f, self.h, self.p, self.q, self.state
        i = np.array([self.index[x] for x in pairs])
        if not len(i):
            raise ValueError("No common intervals")
        j = self.anchor[i]
        prev = quat(f, "anchor_")[i]
        updated = quat(h, "a")[self.hist[i]]
        predicted = quat(f, "imu_")[i]
        solved = quat(f, "solve_")[i]
        fixed = q[j] * prev.inv()
        relative = q[j] * updated.inv()
        delta = p[i] - p[j]
        error = relative.apply(vec(f, "solve_")[i] - vec(h, "a")[self.hist[i]]) - delta
        imu_error = fixed.apply(vec(f, "imu_")[i] - vec(f, "anchor_")[i]) - delta
        rotation = (relative * solved * q[i].inv()).as_rotvec()
        revision = (fixed * updated * q[j].inv()).as_rotvec()
        imu_rotation = (fixed * predicted * q[i].inv()).as_rotvec()
        # Actual tilt error and transverse accelerometer bias are coupled.
        # Express both as gravity-equivalent accelerations in reference coordinates.
        final = q[i] * solved.inv()
        g = np.array([0.0, 0.0, -9.81])
        dg = final.apply(g) - g
        db = -q[i].apply(vec(f, "ba_")[i] - state[i, 6:9])
        v = final.apply(vec(f, "v_")[i]) - state[i, :3]
        s = dict(
            variant=variant,
            intervals=len(i),
            imu_mrad=magnitude(imu_rotation),
            before_anchor_mrad=magnitude((fixed * solved * q[i].inv()).as_rotvec()),
            published_mrad=magnitude(
                (q[j] * quat(f, "out_")[j].inv() * quat(f, "out_")[i] * q[i].inv()).as_rotvec()
            ),
            intervening_mrad=magnitude((quat(f, "out_")[j].inv() * prev).as_rotvec()),
            relative_mrad=magnitude(rotation),
            anchor_revision_mrad=magnitude(revision),
            tilt_revision_mrad=magnitude(revision[:, :2]),
            yaw_revision_mrad=magnitude(revision[:, 2:]),
            imu_mm=magnitude(imu_error),
            relative_mm=magnitude(error),
            along_mm_m=1000 * np.sum(error * delta) / np.sum(delta ** 2),
            speed_mm_s=magnitude(v),
            gravity_mm_s2=magnitude(dg),
            bias_mm_s2=magnitude(db),
            joint_mm_s2=magnitude(dg + db),
            edge_frames=int(sum(f["edge"])),
            prior_resets=int(sum(f["reset"])),
        )
        return s

    def motion(self, path):
        """Compare the actual lightweight output with endpoint subtraction
        and with the simultaneous solve reconstructed from a traced replay."""
        f, q, p, state = self.f, self.q, self.p, self.state
        m = table(path)
        keys = sorted(self.index)
        i = np.array([self.index[k] for k in keys])
        j = self.anchor[i]
        idx = np.searchsorted(m["ns"], f["ns"][i])
        if (
            np.any(idx >= len(m["ns"]))
            or np.any(np.diff(m["ns"]) <= 0)
            or not np.array_equal(m["ns"][idx], f["ns"][i])
            or not np.array_equal(m["previous_ns"][idx], f["ns"][j])
            or not np.array_equal(m["segment"][idx], f["segment"][i])
        ):
            raise ValueError("Motion and trace intervals differ")
        rel = quat(m, "")[idx]
        tr = vec(m, "")[idx]
        dv = vec(m, "dv")[idx]
        from_pub = q[j] * quat(f, "out_")[j].inv()
        delta = p[i] - p[j]
        gt_dv = state[i, :3] - state[j, :3]
        # Detect stale output or an accidentally mismatched build/configuration.
        k = self.hist[i]
        r0 = quat(self.h, "a")[k]
        same_rot = (r0 * rel * quat(f, "solve_")[i].inv()).magnitude()
        same_p = vec(self.h, "a")[k] + r0.apply(tr) - vec(f, "solve_")[i]
        if max(same_rot.max(), norm(same_p).max()) > 1e-8:
            raise ValueError("Motion increment disagrees with simultaneous solve")
        control = next(
            row for name, row in trial_tables(self.base.with_suffix(".trials.csv")) if name == "control"
        )
        sel = np.searchsorted(control["ns"], f["ns"][i])
        if not np.array_equal(control["ns"][sel], f["ns"][i]) or not np.allclose(
            r0.apply(dv), vec(control, "v")[sel] - vec(control, "av")[sel], atol=1e-8, rtol=0
        ):
            raise ValueError("Velocity difference disagrees with simultaneous solve")
        return dict(
            intervals=len(i),
            published_mrad=magnitude((from_pub * quat(f, "out_")[i] * q[i].inv()).as_rotvec()),
            motion_mrad=magnitude((q[j] * rel * q[i].inv()).as_rotvec()),
            published_mm=magnitude(from_pub.apply(vec(f, "out_")[i] - vec(f, "out_")[j]) - delta),
            motion_mm=magnitude(q[j].apply(tr) - delta),
            published_dv_mm_s=magnitude(from_pub.apply(vec(f, "v_")[i] - vec(f, "v_")[j]) - gt_dv),
            motion_dv_mm_s=magnitude(q[j].apply(dv) - gt_dv),
        )

    def probe_solutions(self):
        f, q, p, state = self.f, self.q, self.p, self.state
        indices = np.array(list(self.index.values()))
        valid = np.zeros(len(f["ns"]), dtype=bool)
        valid[indices] = True

        def solve(data):
            i = np.searchsorted(f["ns"], data["ns"])
            if not np.array_equal(f["ns"][i], data["ns"]) or len(set(i)) != len(i):
                raise ValueError("Bad probe timestamps")
            use = valid[i]
            i = i[use]
            j = self.anchor[i]
            if not len(i):
                return None
            a, b = quat(data, "a")[use], quat(data, "b")[use]
            prior = quat(f, "anchor_")[i]
            fixed = q[j] * prior.inv()
            ref = q[j] * a.inv()
            pred = vec(f, "pred_v_")[i]
            initial = vec(f, "av_")[i]
            endpoint = vec(data, "v")[use]
            revised = vec(data, "av")[use]
            velocity_error = fixed.apply(endpoint) - state[i, :3]
            old = fixed.apply(initial) - state[j, :3]
            pre = fixed.apply(pred) - state[i, :3]
            du, da, dr = velocity_terms(
                old, pre, fixed.apply(initial), fixed.apply(revised), velocity_error
            )
            if not np.allclose(old + du + da + dr, velocity_error, rtol=0, atol=1.0e-10):
                raise ValueError("Velocity decomposition failed")
            pub = q[j] * quat(f, "out_")[j].inv()
            start = pub.apply(vec(f, "v_")[j]) - state[j, :3]
            rot = (q[i] * b.inv()).apply(endpoint) - state[i, :3]
            return dict(
                i=i,
                accepted=data["accepted"][use],
                start=start,
                feedback=old - start,
                align=rot - velocity_error,
                final=rot,
                solved=vec(data, "b")[use],
                quat=b,
                anchor_pos=vec(data, "a")[use],
                anchor_rot=a,
                rotation=(ref * b * q[i].inv()).as_rotvec(),
                position=ref.apply(vec(data, "b")[use] - vec(data, "a")[use]) - (p[i] - p[j]),
                tilt=(fixed * a * q[j].inv()).as_rotvec()[:, :2],
                speed=velocity_error,
                anchor=old,
                revised=ref.apply(revised) - state[j, :3],
                in_anchor=ref.apply(endpoint) - state[i, :3],
                pred=pre,
                dimu=du,
                carry=da,
                increment=dr,
                output=fixed.apply(endpoint),
                published=(pub * b * q[i].inv()).as_rotvec(),
            )

        tables = dict(trial_tables(self.base.with_suffix(".trials.csv")))
        control = solve(tables.pop("control"))
        if control is None or not np.array_equal(control["i"], indices):
            raise ValueError("Missing control trial")
        i = indices
        live = (q[self.anchor[i]] * quat(f, "anchor_")[i].inv()).apply(vec(f, "v_")[i])
        if not np.allclose(live, control["output"], rtol=0, atol=1e-8) or not np.array_equal(
            control["accepted"], f["accepted"][i]
        ):
            raise ValueError("Shadow control diverged from online LM")
        k = self.hist[i]

        def same(a, b):
            return np.allclose(a, b, rtol=0, atol=1e-8)

        if not (
            same(control["solved"], vec(f, "solve_")[i])
            and same(control["anchor_pos"], vec(self.h, "a")[k])
            and same((control["quat"].inv() * quat(f, "solve_")[i]).magnitude(), 0.0)
            and same((control["anchor_rot"].inv() * quat(self.h, "a")[k]).magnitude(), 0.0)
        ):
            raise ValueError("Shadow pose differs from the live solution")
        for name, trial in [("control", control)] + [(k, solve(t)) for k, t in tables.items()]:
            if trial is None:
                continue
            ix = np.searchsorted(indices, trial["i"])
            if name != "no_edge" and len(ix) != len(indices):
                raise ValueError(f"Incomplete {name} trial set")
            yield name, trial, control, ix

    def probes(self):
        rows = []
        for name, trial, control, ix in self.probe_solutions():
            row = dict(trial=name, intervals=len(ix), no_step=int(sum(trial["accepted"] == 0)))
            for key in (
                "position",
                "rotation",
                "tilt",
                "published",
                "speed",
                "anchor",
                "pred",
                "dimu",
                "carry",
                "increment",
                "start",
                "feedback",
                "align",
                "final",
            ):
                row[key] = magnitude(trial[key])
            for key in ("position", "rotation", "speed"):
                row[key + "_effect"] = magnitude(trial[key] - control[key][ix])
                row[key + "_delta"] = row[key] - magnitude(control[key][ix])
            # Net change in squared velocity error. Unlike RMS norms these
            # telescope exactly, even for strongly cancelling contributions.
            x = trial["start"]
            for k in ("feedback", "dimu", "carry", "increment", "align"):
                y = x + trial[k]
                row[k + "_mse"] = 1.0e6 * np.mean(np.sum((x + y) * (y - x), axis=1))
                x = y
            if not np.allclose(trial["final"], x, atol=1e-10, rtol=0):
                raise ValueError("Endpoint velocity mismatch")
            rows.append(row)
        return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refs", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", default=["probe", "off", "coupled", "integrated"])
    parser.add_argument(
        "--motion-variant", help="Compare --out-kf-motion from VARIANT-SEQUENCE-timing.motion.csv"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    first = args.variants[0]
    motions = []
    trials, paired, windows, individual = [], [], [], []
    for file in sorted(args.runs.glob(first + "-*-normal.frames.csv")):
        seq = file.name.split("-")[1]
        gt = reference(args.refs, seq)
        runs = {v: Replay(args.runs / f"{v}-{seq}-normal", gt) for v in args.variants}
        common = sorted(set.intersection(*(set(r.index) for r in runs.values())))
        for name, r in runs.items():
            individual.append(dict(sequence=seq, **r.compare(sorted(r.index), name)))
            paired.append(dict(sequence=seq, available=len(r.index), **r.compare(common, name)))
            if len(np.unique(r.f["segment"][r.f["valid"] == 1])) != 1:
                raise ValueError("Cannot analyze multi-segment TUM as a single trajectory")
            for row in segments(np.loadtxt(r.base.with_suffix(".tum")), gt):
                windows.append(dict(sequence=seq, variant=name, **row))
        trials.extend(dict(sequence=seq, **row) for row in runs[first].probes())
        if args.motion_variant:
            path = args.runs / f"{args.motion_variant}-{seq}-timing.motion.csv"
            motions.append(dict(sequence=seq, **runs[first].motion(path)))
    if not paired:
        parser.error("No matching traces")
    labels = {(row["sequence"], row["variant"]) for row in individual}
    if motions:
        labels.update((row["sequence"], args.motion_variant) for row in motions)
        write(args.output / "motion.csv", motions)
    timing = list(runtime(args.runs, None, labels))
    if timing:
        write(args.output / "runtime.csv", timing)
    for name, rows in [
        ("paired", paired),
        ("individual", individual),
        ("trials", trials),
        ("windows", windows),
    ]:
        write(args.output / (name + ".csv"), rows)


if __name__ == "__main__":
    main()
