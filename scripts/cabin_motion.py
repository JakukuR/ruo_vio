"""Offline signed height of one stop-to-stop ride with a cabin-fixed stereo camera."""
import argparse
from contextlib import nullcontext
import json
import shutil
import tempfile
from pathlib import Path
import struct

import cv2
import numpy as np
from scipy.integrate import cumulative_trapezoid, trapezoid
import yaml


def _read(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("truncated stereo packet")
    return data


def _packets(stream, width, height):
    while header := stream.read(12):
        if len(header) != 12:
            raise ValueError("truncated packet header")
        stamp, count = struct.unpack("<qI", header)
        if count > 10000:
            raise ValueError("expected paired image packets")
        measurements = list(struct.iter_unpack("<q6d", _read(stream, 56 * count)))
        pixels = _read(stream, 2 * width * height)
        yield stamp, measurements, np.frombuffer(pixels, np.uint8).reshape(2, height, width)


def _reject(reason):
    return dict(accepted=False, height_m=None, reason=reason)


def _reference_view(pair):
    # Correlation with a fixed view catches even very slow cumulative motion.
    _, h, w = pair.shape
    size = min(w, 160), min(h, 100)
    view = np.array([cv2.resize(eye, size, interpolation=cv2.INTER_AREA)
                     for eye in pair], dtype=np.float32).reshape(2, -1)
    view -= view.mean(axis=1, keepdims=True)
    scale = view.std(axis=1, keepdims=True)
    if scale.min() < 6.:
        return None
    return view / scale


def _write_relative(packets, stream, corrections):
    index = 0
    for stamp, batch, pair in packets:
        stream.write(struct.pack("<qI", stamp, len(batch)))
        for sample in batch:
            acc = sample[4:] - corrections[index]
            stream.write(struct.pack("<q6d", *sample[:4], *acc))
            index += 1
        stream.write(pair.tobytes())


def estimate_ride(stream, width, height, *, start_s=0., end_s=None, offset_s=0.,
                  relative_stream=None):
    """Estimate relative vertical displacement in metres. Never updates VIO state."""
    samples = []
    if width <= 0 or height <= 0 or start_s < 0 or (end_s is not None and end_s <= start_s):
        raise ValueError("invalid frame size or ride interval")
    if relative_stream is stream:
        raise ValueError("use a separate cabin-relative output")
    original_position = stream.tell() if relative_stream is not None else None
    reference = previous = origin = first_stamp = None
    for stamp, batch, pair in _packets(stream, width, height):
        if origin is None:
            origin = stamp
        elapsed = (stamp - origin) * 1e-9
        if elapsed < start_s:
            continue
        if end_s is not None and elapsed > end_s:
            break
        if not batch or abs(batch[-1][0] - round(offset_s * 1e9) - stamp) > 50_000_000:
            return _reject("unmatched_imu")
        if previous is not None and not 0 < stamp - previous <= 150_000_000:
            return _reject("image_gap")
        previous = stamp
        if first_stamp is None:
            first_stamp = stamp
        view = _reference_view(pair)
        if view is None:
            return _reject("weak_texture")
        if reference is None:
            reference = view
        elif (view * reference).mean(axis=1).min() < .95:
            return _reject("relative_motion")
        samples.extend(batch)
    if len(samples) < 100:
        return _reject("insufficient_imu")
    stamps = np.array([m[0] for m in samples], np.int64)
    t = (stamps - stamps[0]) * 1e-9
    if np.any(np.diff(t) <= 0) or np.max(np.diff(t)) > .03:
        return _reject("imu_gap")
    if t[-1] < 3.:
        return _reject("insufficient_rest")
    data = np.array([m[1:] for m in samples])
    if not np.isfinite(data).all():
        return _reject("invalid_imu")
    gyro, acc = data[:, :3], data[:, 3:]
    first, last = t < 1., t > t[-1] - 1.
    initial, final = acc[first].mean(axis=0), acc[last].mean(axis=0)
    if not 8. < np.linalg.norm(initial) < 12. or np.linalg.norm(final - initial) > .12:
        return _reject("unstable_reference")
    if np.max(np.linalg.norm(gyro - gyro[first].mean(axis=0), axis=1)) > .08:
        return _reject("rotation")

    # Subtract the slow change in baseline observed between the endpoint rests.
    up = initial / np.linalg.norm(initial)
    fraction = (t - t[first].mean()) / (t[last].mean() - t[first].mean())
    linear = acc - initial - fraction[:, None] * (final - initial)
    # Inspect 100 ms time bins, retaining the raw IMU timestamps for integration.
    edges = np.linspace(0., t[-1], round(t[-1] * 10) + 1)
    impulse = cumulative_trapezoid(linear, t, axis=0, initial=0.)
    grid = np.column_stack([np.interp(edges, t, axis) for axis in impulse.T])
    bins = np.diff(grid, axis=0) / np.diff(edges)[:, None]
    axial = bins @ up
    if np.max(np.linalg.norm(bins - axial[:, None] * up, axis=1)) > .20:
        return _reject("transverse_motion")
    if np.max(np.abs(axial[np.r_[:10, -10:0]])) > .12:
        return _reject("moving_endpoint")
    # Require a launch and a brake before enforcing terminal zero speed.
    active = np.sign(axial[np.abs(axial) > .15])
    if len(active) < 4 or np.count_nonzero(np.diff(active)) != 1:
        return _reject("no_single_ride")
    velocity = impulse @ up
    closure = float(velocity[-1])
    peak = np.max(np.abs(velocity))
    if peak < .25 or abs(closure) > min(.15, .2 * peak):
        return _reject("velocity_closure")
    velocity -= closure * t / t[-1]
    displacement = trapezoid(velocity, t)
    if relative_stream is not None:
        # Remove only the band-limited axial motion. Preserve the other IMU
        # components, sensor noise, timestamps and all original images.
        centers = .5 * (edges[1:] + edges[:-1])
        correction = np.interp(t, centers, axial) - closure / t[-1]
        stream.seek(original_position)

        def selected():
            for frame in _packets(stream, width, height):
                if frame[0] > previous:
                    break
                if frame[0] >= first_stamp:
                    yield frame

        _write_relative(selected(), relative_stream, correction[:, None] * up)
    return dict(accepted=True, height_m=float(displacement), closure_mps=closure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packets", type=Path, help="paired sensor.packets")
    parser.add_argument("config", type=Path, help="VIO YAML with image sizes and IMU time offset")
    parser.add_argument("--start-s", type=float, default=0., help="seconds from first exposure")
    parser.add_argument("--end-s", type=float, help="end of clip including final rest")
    parser.add_argument("--relative-packets", type=Path, help="new file for accepted clips only")
    args = parser.parse_args()
    rig = yaml.safe_load(args.config.read_text())["rig"]
    width, height = (int(rig["left"][key]) for key in ("width", "height"))
    if any(rig["right"][key] != rig["left"][key] for key in ("width", "height")):
        parser.error("paired cameras must use the same dimensions")
    target = tempfile.TemporaryFile() if args.relative_packets else nullcontext()
    with args.packets.open("rb") as stream, target as relative:
        result = estimate_ride(stream, width, height, start_s=args.start_s, end_s=args.end_s,
                               offset_s=rig.get("cam_imu_time_offset_s", 0.), relative_stream=relative)
        if relative is not None and result["accepted"]:
            relative.seek(0)
            with args.relative_packets.open("xb") as destination:
                shutil.copyfileobj(relative, destination)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
