#!/usr/bin/env python3
"""Local VIO diagnostics. No whole-trajectory transform or scale fitting."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot, Slerp


def norm(x):
    return np.linalg.norm(x, axis=-1)


def rms(x):
    return np.sqrt(np.mean(np.square(x)))


def write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def interpolate(gt, ts):
    # Use seconds relative to the first reference sample for SO(3) interpolation.
    times = (gt[:, 0] - gt[0, 0]) * 1e-9
    t = (ts - gt[0, 0]) * 1e-9
    if np.any(np.diff(times) <= 0):
        raise ValueError("Reference timestamps must be increasing")
    w = (t >= 0) & (t <= times[-1])
    t = t.clip(0, times[-1])
    q = Slerp(times, Rot.from_quat(gt[:, [5, 6, 7, 4]]))(t)
    v = np.column_stack([np.interp(t, times, col) for col in gt[:, 1:].T])
    return w, v[:, :3], q, v[:, 7:]


def segments(tum, gt, durations=(0.5, 5, 30)):
    """Exact endpoint decomposition into local displacement and attitude transport.
    Components are vectors and need not be orthogonal. Never add their RMS values.
    """
    t = tum[:, 0]
    valid, pos, rot, _ = interpolate(gt, t * 1e9)
    align = rot * Rot.from_quat(tum[:, 4:8]).inv()
    corrected = align[:-1].apply(np.diff(tum[:, 1:4], axis=0))
    path = np.vstack([np.zeros(3), np.cumsum(corrected, axis=0)])
    # Some image streams have 100 ms steps. Pair by time, never by frame number.
    if np.any(np.diff(t) <= 0):
        raise ValueError("Non-monotone output")
    gaps = np.r_[0, np.cumsum(np.diff(t) > 0.101)]
    for seconds in durations:
        i = np.arange(len(t))
        j = np.searchsorted(t, t + seconds - 0.005).clip(0, len(t) - 1)
        keep = valid[i] & valid[j] & (gaps[i] == gaps[j]) & (abs(t[j] - t[i] - seconds) < 0.005)
        i, j = i[keep], j[keep]
        if not len(i):
            continue
        ref = pos[j] - pos[i]
        pred = align[i].apply(tum[j, 1:4] - tum[i, 1:4])
        err = pred - ref
        local = path[j] - path[i] - ref
        angular = err - local
        angle = (align[i] * align[j].inv()).as_rotvec()
        yield dict(
            seconds=seconds,
            count=len(i),
            rpe_cm=100 * rms(norm(err)),
            local_cm=100 * rms(norm(local)),
            transport_cm=100 * rms(norm(angular)),
            chord_bias_cm=100 * np.mean(norm(pred) - norm(ref)),
            yaw_deg=np.rad2deg(rms(angle[:, 2])),
            tilt_deg=np.rad2deg(rms(norm(angle[:, :2]))),
            worst_s=t[i[np.argmax(norm(err))]] - t[0],
            worst_cm=100 * norm(err).max(),
        )


def reference(root, seq):
    return np.loadtxt(root / seq / "mav0/state_groundtruth_estimate0/data.csv", delimiter=",")


def archived(folder, refs):
    for f in sorted(folder.glob("*-normal-original.tum")):
        seq = f.name.split("-")[0]
        gt = reference(refs, seq)
        for label in ["original", "bearing", "patch", "joint"]:
            p = folder / f"{seq}-normal-{label}.tum"
            for row in segments(np.loadtxt(p), gt):
                yield dict(sequence=seq, variant=label, **row)


def table(path):
    with path.open() as f:
        names = f.readline().strip().split(",")
        return dict(zip(names, np.loadtxt(f, delimiter=",", ndmin=2).T))


def vec(d, prefix):
    return np.column_stack([d[prefix + k] for k in "xyz"])


def quat(d, prefix):
    return Rot.from_quat(np.column_stack([d[prefix + k] for k in ("qx", "qy", "qz", "qw")]))


def integrate_raw(raw, start, end, bg, ba):
    """Replay calibrated raw samples, without conditioner or state feedback.
    EuRoC image endpoints must coincide with samples to within 1 us.
    """
    t = raw[:, 0]
    if len(t) < 2 or np.any(np.diff(t) <= 0):
        raise ValueError("Non-monotone or incomplete IMU stream")

    def nearest(ns):
        hi = np.searchsorted(t, ns).clip(1, len(t) - 1)
        return hi - (abs(t[hi - 1] - ns) < abs(t[hi] - ns))

    l, r = nearest(start), nearest(end)
    valid = (abs(t[l] - start) < 1000) & (abs(t[r] - end) < 1000) & (r > l)
    if not np.any(valid):
        raise ValueError("No raw IMU intervals coincide with camera exposure times")
    p = np.zeros_like(bg, dtype=float)
    v = np.zeros_like(bg, dtype=float)
    rot = Rot.identity(len(l))
    for k in range(int(max((r - l)[valid]))):
        j = np.minimum(l + k, len(t) - 2)
        dt = (np.where(j < r, t[j + 1] - t[j], 0) * 1e-9)[:, None]
        dr = Rot.from_rotvec(dt * ((raw[j, 1:4] + raw[j + 1, 1:4]) / 2 - bg))
        nxt = rot * dr
        acc = (rot.apply(raw[j, 4:7] - ba) + nxt.apply(raw[j + 1, 4:7] - ba)) / 2
        p += dt * (v + dt * acc / 2)
        v += dt * acc
        rot = nxt
    return valid, p, rot, v


def integrated_velocity(gt, ns):
    """Reference position change implied by the reference velocity channel."""
    dt = np.diff(gt[:, 0])[:, None] * 1e-9
    steps = dt * (gt[1:, 8:11] + gt[:-1, 8:11]) / 2
    sums = np.vstack((np.zeros(3), np.cumsum(steps, axis=0)))
    return np.column_stack([np.interp(ns, gt[:, 0], col) for col in sums.T])


def stages(base, gt, raw=None):
    f = table(Path(str(base) + ".frames.csv"))
    ns = f["ns"]
    ok, p, q, state = interpolate(gt, ns)
    a = np.searchsorted(ns, f["anchor_ns"]).clip(0, len(ns) - 1)
    valid = ok & ok[a] & (f["valid"] == 1) & (f["valid"][a] == 1) & (f["segment"] == f["segment"][a])
    valid &= (f["anchor_ns"] == ns[a]) & (ns > ns[a]) & (f["attempts"] > 0)
    # Scaling and signed biases use non-overlapping keyframe intervals only.
    i = np.flatnonzero(valid & (f["kf"] == 1) & (f["still"] == 0))
    if not len(i):
        raise ValueError("No valid moving LM keyframe intervals")
    j = a[i]
    if np.any(j[1:] < i[:-1]):
        raise ValueError("Overlapping keyframe intervals")
    if not np.all(np.diff(ns) > 0):
        raise ValueError("Non-monotone frame times")
    dt = (ns[i] - ns[j])[:, None] * 1e-9
    delta = p[i] - p[j]
    align = q[j] * quat(f, "anchor_")[i].inv()
    v = (align.apply(vec(f, "av_")[i]) - state[j, :3]) * dt
    g = np.array([0.0, 0.0, -9.81])
    tilt = (align.apply(g) - g) * 0.5 * dt ** 2

    def err(stage):
        return align.apply(vec(f, stage + "_")[i] - vec(f, "anchor_")[i]) - delta

    imu, seed, solved, out = [err(k) for k in ("imu", "seed", "solve", "out")]
    inertial = imu - v - tilt
    change = solved - seed

    def mm(x):
        return 1000 * rms(norm(x))

    def bias(x):
        return 1000 * np.sum(x * delta) / np.sum(delta * delta)

    r = dict(
        frames=len(ns),
        valid=int(f["valid"].sum()),
        stationary=int(f["still"].sum()),
        edges=int(f["edge"].sum()),
        kf_intervals=len(i),
        median_dt_ms=np.median(dt) * 1000,
        marginalized=int(sum(f["marg"] >= 0)),
        interior=int(sum(f["marg"] > 0)),
        prior_resets=int(f["reset"].sum()),
        carried=np.mean(f["carried"][i]),
        new_points=np.mean(f["new_points"][i]),
        reproj_px=np.mean(f["reproj"][i]),
        rejected=int(sum(f["attempts"] - f["accepted"])),
        zero_step=int(sum((f["attempts"] > 0) & (f["accepted"] == 0))),
        vel_mm=mm(v),
        tilt_mm=mm(tilt),
        inertial_mm=mm(inertial),
        imu_mm=mm(imu),
        pnp_changes=int(sum(norm(seed - imu) > 1e-9)),
        seed_mm=mm(seed),
        solve_mm=mm(solved),
        publish_mm=mm(out),
        correction_mm=mm(change),
        solve_better=np.mean(norm(solved) < norm(seed)),
        bg_mrad_s=mm(vec(f, "abg_")[i] - state[j, 3:6]),
        ba_mm_s2=mm(vec(f, "aba_")[i] - state[j, 6:9]),
    )
    first_solve = np.flatnonzero(f["attempts"] > 0)[0]
    r.update(
        held_s=(ns[first_solve - 1] - ns[np.flatnonzero(f["valid"])[0]]) * 1e-9,
        launch_carried=int(f["carried"][first_solve]),
        launch_new=int(f["new_points"][first_solve]),
        retained=int(f["retained"].sum()) if "retained" in f else None,
        conditional_rows=int(f["conditional_rows"].sum()) if "conditional_rows" in f else None,
    )
    for k, w in [
        ("v", v),
        ("g", tilt),
        ("pre", inertial),
        ("pnp", seed - imu),
        ("lm", change),
        ("publish", out - solved),
        ("total", out),
    ]:
        r[k + "_mm_m"] = bias(w)
    for name in ("imu", "seed", "solve", "out"):
        rotation = align * quat(f, name + "_")[i] * q[i].inv()
        r[name + "_mrad"] = mm(rotation.as_rotvec())

    # For each pair of successive KFs, compare the same displacement at
    # publication and at the final solve in which both states still exist.
    r.update({k: None for k in "revisited first_mm last_mm lag_ms first_mm_m last_mm_m".split()})
    h = table(Path(str(base) + ".history.csv"))
    frame = np.searchsorted(ns, h["ns"])
    stamp = np.searchsorted(ns, h["knot_ns"])
    pairs = {(u, w): k for k, (u, w) in enumerate(zip(j, i))}
    last = {}
    for k in np.flatnonzero((frame[1:] == frame[:-1]) & (f["valid"][frame[1:]] == 1)):
        key = (stamp[k], stamp[k + 1])
        if key in pairs and f["segment"][frame[k]] == f["segment"][stamp[k]]:
            last[pairs[key]] = k
    m = np.array(list(last), dtype=int)
    l = np.array(list(last.values()), dtype=int)
    if len(l):
        late = (q[j[m]] * quat(h, "a")[l].inv()).apply(vec(h, "a")[l + 1] - vec(h, "a")[l]) - delta[m]
        first = (q[j[m]] * quat(f, "out_")[j[m]].inv()).apply(
            vec(f, "out_")[i[m]] - vec(f, "out_")[j[m]]
        ) - delta[m]
        r.update(
            revisited=len(m),
            first_mm=mm(first),
            last_mm=mm(late),
            lag_ms=np.median(ns[frame[l]] - ns[i[m]]) * 1e-6,
            first_mm_m=1000 * np.sum(first * delta[m]) / np.sum(delta[m] ** 2),
            last_mm_m=1000 * np.sum(late * delta[m]) / np.sum(delta[m] ** 2),
        )
    series = [
        dict(
            ns=int(ns[u]),
            start_s=(ns[w] - ns[0]) * 1e-9,
            dt_ms=dt[k, 0] * 1e3,
            kf=u,
            imu_mm=1000 * norm(imu[k]),
            solve_mm=1000 * norm(solved[k]),
            vel_mm=1000 * norm(v[k]),
            inertial_mm=1000 * norm(inertial[k]),
            tilt_mm=1000 * norm(tilt[k]),
            carried=int(f["carried"][u]),
            marginal_index=int(f["marg"][u]),
            reproj_px=f["reproj"][u],
            attempts=int(f["attempts"][u]),
            accepted=int(f["accepted"][u]),
        )
        for k, (u, w) in enumerate(zip(i, j))
    ]
    if raw is not None:
        good, raw_p, raw_r, raw_v = integrate_raw(
            raw, ns[j], ns[i], vec(f, "abg_")[i], vec(f, "aba_")[i]
        )
        _, true_p, true_r, true_v = integrate_raw(raw, ns[j], ns[i], state[j, 3:6], state[j, 6:9])
        path = integrated_velocity(gt, ns)
        consistency = path[i] - path[j] - delta
        bias_effect = q[j].apply(raw_p - true_p)
        ref_replay = state[j, :3] * dt + 0.5 * g * dt ** 2 + q[j].apply(true_p) - delta
        extra = inertial - ref_replay - bias_effect
        angles = (q[j] * raw_r * quat(f, "imu_")[i].inv() * align.inv()).as_rotvec()
        ref_angles = (q[j] * true_r * q[i].inv()).as_rotvec()
        r.update(
            raw_count=int(good.sum()),
            ref_velocity_mm=mm(consistency[good]),
            ref_velocity_max_mm=1000 * max(norm(consistency[good])),
            bias_effect_mm=mm(bias_effect[good]),
            ref_replay_mm=mm(ref_replay[good]),
            ref_replay_mrad=mm(ref_angles[good]),
            raw_gap_mm=mm(extra[good]),
            raw_gap_mrad=mm(angles[good]),
            ref_replay_minus_v_mm=mm((ref_replay - consistency)[good]),
        )
        for name, values in [
            ("ref_velocity", consistency),
            ("ref_replay", ref_replay),
            ("bias_effect", bias_effect),
            ("raw_gap", extra),
        ]:
            for z, d in enumerate(series):
                d[name + "_mm"] = 1000 * norm(values[z]) if good[z] else ""
        # Velocity in the reference frame at each anchor. The remainder
        # after raw prediction includes conditioner, solver and publication.
        # Re-expressing the same final value at the current attitude is
        # separate from a velocity update in a fixed coordinate system.
        published = q * quat(f, "out_").inv()
        old_v = published[j].apply(vec(f, "v_")[j]) - state[j, :3]
        prior_v = v / dt
        grav = (align.apply(g) - g) * dt
        db = q[j].apply(raw_v - true_v)
        raw_delta = g * dt + q[j].apply(true_v) - (state[i, :3] - state[j, :3])
        predicted_v = prior_v + grav + db + raw_delta
        post_v = align.apply(vec(f, "v_")[i]) - state[i, :3]
        final_v = published[i].apply(vec(f, "v_")[i]) - state[i, :3]
        r.update(
            old_v_mm_s=mm(old_v[good]),
            anchor_v_mm_s=mm(prior_v[good]),
            feedback_mm_s=mm((prior_v - old_v)[good]),
            grav_mm_s=mm(grav[good]),
            db_mm_s=mm(db[good]),
            coupled_mm_s=mm((db + grav)[good]),
            reference_dv_mm_s=mm(raw_delta[good]),
            predicted_v_mm_s=mm(predicted_v[good]),
            post_v_mm_s=mm(post_v[good]),
            final_v_mm_s=mm(final_v[good]),
            post_change_mm_s=mm((post_v - predicted_v)[good]),
            rotation_change_mm_s=mm((final_v - post_v)[good]),
        )
        for z, d in enumerate(series):
            d.update(
                anchor_v_mm_s=1000 * norm(prior_v[z]),
                final_v_mm_s=1000 * norm(final_v[z]),
                predicted_v_mm_s=1000 * norm(predicted_v[z]) if good[z] else "",
                coupled_mm_s=1000 * norm(db[z] + grav[z]) if good[z] else "",
            )
    return r, series


def subtract_frame_median(frame, values, valid):
    """Center signed errors within a frame pair, preserving track-major order."""
    result = np.full(len(frame), np.nan)
    if np.any(valid):
        ix = np.flatnonzero(valid)
        ix = ix[np.argsort(frame[ix])]
        for group in np.split(ix, np.flatnonzero(np.diff(frame[ix])) + 1):
            result[group] = values[group] - np.median(values[group])
    return result


def disjoint_pairs(ids, frame, ok, segment):
    """Indices of disjoint increments in track-major, time-sorted observations."""
    return np.flatnonzero(
        (ids[:-2] == ids[2:])
        & (segment[:-2] == segment[2:])
        & (frame[2:] == frame[:-2] + 2)
        & ok[:-2] & ok[2:]
    )


def tangent_errors(prediction, residual, axis, focal):
    """Signed pixel error along the image motion induced by rotation about axis."""
    d = np.cross(axis, prediction)
    j = focal * (d[:, :2] * prediction[:, 2:] - prediction[:, :2] * d[:, 2:])
    length = norm(j)
    return np.divide(
        np.sum(j * residual, axis=1), length, out=np.full(len(j), np.nan), where=length > 1e-12
    )


def vision(base, gt, rig):
    """Check accepted rays before backend gating. Pixel units are on the
    undistorted focal plane. Temporal residuals also contain reference error.
    """
    import cv2

    f = table(Path(str(base) + ".frames.csv"))
    m = table(Path(str(base) + ".matches.csv"))
    ok, p, q, _ = interpolate(gt, f["ns"])
    frames = np.searchsorted(f["ns"], m["ns"])

    def rays(cam, x, y):
        if cam["model"] != "pinhole_radtan":
            raise ValueError("Expected calibrated pinhole_radtan cameras")
        K = np.array([[cam["fx"], 0.0, cam["cx"]], [0.0, cam["fy"], cam["cy"]], [0.0, 0.0, 1.0]])
        pts = np.column_stack((x, y)).reshape(-1, 1, 2)
        xy = cv2.undistortPointsIter(
            pts,
            K,
            np.array(cam["distortion"]),
            None,
            None,
            (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 20, 1e-10),
        )
        return np.column_stack((xy[:, 0], np.ones(len(xy))))

    def epi(n, b, cam):
        denom = norm(n[:, :2] / np.array([cam["fx"], cam["fy"]]))
        return np.sum(n * b, axis=1) / np.maximum(denom, 1e-15)

    left, right = rig["left"], rig["right"]
    T = np.array(rig["t_b_c0"]).reshape(4, 4)
    rel = np.linalg.inv(np.array(rig["t_b_c1"]).reshape(4, 4)) @ T
    # Exclude initialization and the held stationary anchor.
    active = (f["anchor_ns"][frames] > 0) & (f["valid"][frames] == 1)
    stereo = (m["stereo"] > 0) & active
    a = rays(left, m["x"], m["y"])
    b = rays(right, m["u"][stereo], m["v"][stereo])
    ar = a[stereo] @ rel[:3, :3].T
    e = epi(np.cross(rel[:3, 3], ar), b, right)
    # Inverse depth on the measured left ray using the right projection.
    aa = np.cross(b, ar)
    bb = np.cross(b, rel[:3, 3])
    rho = np.zeros(len(a))
    rho[stereo] = -np.sum(aa * bb, axis=1) / np.maximum(np.sum(bb * bb, axis=1), 1e-15)
    order = np.lexsort((frames, m["id"]))
    u, w = order[:-1], order[1:]
    i, j = frames[u], frames[w]
    mask = (
        (m["id"][u] == m["id"][w]) & (j == i + 1) & ok[i] & ok[j] & (f["segment"][i] == f["segment"][j])
    )
    mask &= active[u] & active[w] & (f["valid"][i] == 1) & (f["valid"][j] == 1) & (m["age"][w] > 1)
    u, w, i, j = [v[mask] for v in (u, w, i, j)]
    C = p + q.apply(T[:3, 3])
    Q = q * Rot.from_matrix(T[:3, :3])
    t = Q[1:].inv().apply(C[:-1] - C[1:])[i]
    ray = (Q[1:].inv() * Q[:-1])[i].apply(a[u])
    normal = np.cross(t, ray)
    moving = (norm(t) > 0.01) & (norm(normal[:, :2]) > 1e-6)
    err = epi(normal[moving], a[w[moving]], left)

    def project(d):
        return d[:, :2] / np.maximum(d[:, 2:], 1e-9) * np.array([left["fx"], left["fy"]])

    pred = ray + t * rho[u, None]
    parallax = project(pred) - project(ray)
    pixel = project(a[w]) - project(pred)
    use = moving & (rho[u] > 0) & (pred[:, 2] > 0.1) & (norm(parallax) > 1.0)
    along = np.sum(parallax * pixel, axis=1) / np.maximum(norm(parallax), 1e-12)
    mask_phase = active & (m["age"] > 1)
    r = dict(
        matches=int(sum(active)),
        stereo=int(sum(stereo)),
        stereo_median_px=np.median(e),
        stereo_p90_px=np.percentile(abs(e), 90),
        temporal=len(err),
        temporal_median_abs_px=np.median(abs(err)),
        temporal_p90_px=np.percentile(abs(err), 90),
        predictions=int(sum(use)),
        along_median_px=np.median(along[use]),
        prediction_p90_px=np.percentile(norm(pixel[use]), 90),
    )
    for axis in "xy":
        # A uniform fractional pixel phase has zero first cosine moment.
        r["phase_" + axis] = np.mean(np.cos(2 * np.pi * m[axis][mask_phase]))
    for label, g in [("near", rho[u] >= 1 / 12), ("far", rho[u] < 1 / 12)]:
        group = g & use
        r[label + "_n"] = int(sum(group))
        r[label + "_along_px"] = np.median(along[group]) if np.any(group) else None
    # Stereo at the first exposure provides depth without using the second
    # left pixel. Residuals still include stereo and reference uncertainty.
    focal = np.array([left["fx"], left["fy"]])
    up = Q.inv().apply([0., 0., 1.])[j]
    supported = (rho[u] > 0) & (pred[:, 2] > 0.1)
    for label, axis in (("roll", [0., 0., 1.]), ("yaw", up)):
        slip = tangent_errors(pred, pixel, axis, focal)
        valid = supported & np.isfinite(slip)
        for age, subset in (("all", valid), ("mature", valid & (m["age"][u] >= 10))):
            key = f"{label}_{age}"
            r[key + "_n"] = int(sum(subset))
            for percentile in (50, 90):
                r[f"{key}_p{percentile}_px"] = (
                    np.percentile(abs(slip[subset]), percentile) if np.any(subset) else None
                )
        # Lag two pairs (t,t+1) with (t+2,t+3). Adjacent displacements
        # would share a pixel with opposite signs even under white noise.
        paired = disjoint_pairs(m["id"][u], i, valid, f["segment"][i])
        r[label + "_pairs"] = len(paired)
        r[label + "_lag2_rank"] = None
        r[label + "_centered_lag2_rank"] = None
        if len(paired) > 1:
            from scipy.stats import spearmanr

            centered = subtract_frame_median(i, slip, valid)
            for suffix, values in (("_lag2_rank", slip), ("_centered_lag2_rank", centered)):
                first, second = values[paired], values[paired + 2]
                if np.ptp(first) > 0 and np.ptp(second) > 0:
                    r[label + suffix] = spearmanr(first, second)[0]
    return r


def launch(f, gt):
    """Common relative pose error at fixed times from last held state."""
    ns = f["ns"]
    ok, p, q, _ = interpolate(gt, ns)
    k = np.flatnonzero(f["attempts"] > 0)[0]
    if k == 0 or ns[k - 1] != f["anchor_ns"][k]:
        raise ValueError("No preceding exposure for launch")
    h = k - 1
    out = vec(f, "out_")
    align = q[h] * quat(f, "out_")[h].inv()
    r = dict(carried=int(f["carried"][k]), new_points=int(f["new_points"][k]), reproj_px=f["reproj"][k])
    for ms in (50, 500, 1000, 2000, 5000):
        j = np.argmin(abs(ns - ns[h] - ms * 1e6))
        valid = ok[h] and ok[j] and f["valid"][j] and f["segment"][h] == f["segment"][j]
        r[f"at_{ms}ms_mm"] = (
            1000 * norm(align.apply(out[j] - out[h]) - (p[j] - p[h]))
            if valid and abs(ns[j] - ns[h] - ms * 1e6) < 1000000
            else None
        )
    return r


def runtime(folder, archive, labels):
    """Parse runner summaries. Exclude instrumented latency readings."""
    import re

    columns = (
        "valid lost init_s recoveries mean_recovery_s reloc_entries gyro_repairs accel_repairs "
        "notch_samples imu_timing_resets motion_rejections inertial_restarts segments "
        "avg_tracked avg_track_len stereo_rate stereo_epi_px avg_frontend_ms avg_backend_ms "
        "avg_frame_ms frame_p50_ms frame_p99_ms"
    ).split()
    for seq, variant in sorted(labels):
        names = [(case, folder / f"{variant}-{seq}-{case}.log") for case in ("timing", "light", "black")]
        if archive and variant == "base":
            names.extend(
                (case, archive / f"{seq}-{case}-original.log")
                for case in ("light", "blackout")
                if not (folder / f'base-{seq}-{case.removesuffix("out")}.log').exists()
            )
        for mode, file in names:
            if not file.exists():
                continue
            match = re.search(r"Processed (\d+) frames, (.*)", file.read_text())
            if not match:
                raise ValueError(f"Incomplete runner log: {file}")
            data = dict(pair.split("=", 1) for pair in match.group(2).split(", "))
            yield dict(
                sequence=seq,
                variant=variant,
                case={"black": "blackout", "timing": "normal"}.get(mode, mode),
                source="archive" if file.parent == archive else "replay",
                frames=match.group(1),
                **{k: data.get(k, "") for k in columns},
            )


def analyze(folder, refs, output, rig, variants, archive=None):
    """Read one trace prefix per sequence and variant, writing compact
    summaries and the actual intervals used to audit outliers."""
    output.mkdir(parents=True, exist_ok=True)
    summaries, windows, front = [], [], []
    starts = []
    files = sorted(folder.glob("*-normal.frames.csv"))
    if not files:
        raise ValueError("Expected VARIANT-SEQUENCE-normal.frames.csv")
    for file in files:
        variant, seq, _ = file.name.split("-", 2)
        base = file.with_name(file.name.removesuffix(".frames.csv"))
        if variants and variant not in variants:
            continue
        gt = reference(refs, seq)
        raw = np.loadtxt(refs / seq / "mav0/imu0/data.csv", delimiter=",")
        label = dict(sequence=seq, variant=variant)
        summary, series = stages(base, gt, raw)
        summaries.append(dict(**label, **summary))
        write(output / (base.name + ".intervals.csv"), series)
        if rig:
            front.append(dict(**label, **vision(base, gt, rig)))
        frames = table(file)
        starts.append(dict(**label, **launch(frames, gt)))
        if len(np.unique(frames["segment"][frames["valid"] > 0])) != 1:
            raise ValueError(f"{base}: split segments before computing local windows")
        for row in segments(np.loadtxt(base.with_suffix(".tum")), gt):
            windows.append(dict(**label, **row))
    if not summaries:
        raise ValueError("No matching traces")
    write(output / "stages.csv", summaries)
    write(output / "windows.csv", windows)
    write(output / "launch.csv", starts)
    if front:
        write(output / "vision.csv", front)
    labels = {(r["sequence"], r["variant"]) for r in summaries}
    logs = list(runtime(folder, archive, labels))
    if logs:
        write(output / "runtime.csv", logs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refs", required=True, type=Path, help="EuRoC root containing SEQUENCE/mav0")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--archive", type=Path, help="Directory of four archived normal TUM variants")
    parser.add_argument(
        "--traces", type=Path, help="Directory of VARIANT-SEQUENCE-normal traces and TUM files"
    )
    parser.add_argument("--config", type=Path, help="Enable frontend diagnostics using this rig YAML")
    parser.add_argument("--variants", nargs="+", help="Only process these trace variants")
    args = parser.parse_args()
    if not (args.traces or args.archive):
        parser.error("Specify --archive or --traces")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.archive:
        rows = list(archived(args.archive, args.refs))
        if not rows:
            parser.error("No archived TUM files")
        write(args.output / "segments.csv", rows)
    if args.traces:
        rig = None
        if args.config:
            import yaml

            rig = yaml.safe_load(args.config.read_text())["rig"]
        analyze(args.traces, args.refs, args.output, rig, args.variants, args.archive)


if __name__ == "__main__":
    main()
