#!/usr/bin/env python3
"""Lightweight zero-matplotlib trajectory plotter using NumPy + Pillow."""
import argparse
import numpy as np
from PIL import Image, ImageDraw


def draw_panel(img, box, xs, ys, color, title, xlabel, ylabel, xs_ref=None, ys_ref=None,
               ref_color=(170, 170, 170), equal_aspect=False):
    draw = ImageDraw.Draw(img)
    x0, y0, x1, y1 = box
    draw.rectangle(box, fill=(250, 250, 252), outline=(180, 185, 195), width=2)
    pad_l, pad_r, pad_t, pad_b = 58, 20, 34, 38
    px0, py0, px1, py1 = x0 + pad_l, y0 + pad_t, x1 - pad_r, y1 - pad_b
    draw.rectangle([px0, py0, px1, py1], fill=(255, 255, 255), outline=(210, 215, 225), width=1)

    all_x = xs if xs_ref is None else np.concatenate([xs, xs_ref])
    all_y = ys if ys_ref is None else np.concatenate([ys, ys_ref])
    xmin, xmax = float(np.min(all_x)), float(np.max(all_x))
    ymin, ymax = float(np.min(all_y)), float(np.max(all_y))
    xr = max(xmax - xmin, 1.0)
    yr = max(ymax - ymin, 1.0)
    xmin -= 0.08 * xr
    xmax += 0.08 * xr
    ymin -= 0.08 * yr
    ymax += 0.08 * yr
    if equal_aspect:
        cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
        pw, ph = px1 - px0, py1 - py0
        scale = max((xmax - xmin) / pw, (ymax - ymin) / ph)
        xmin, xmax = cx - 0.5 * scale * pw, cx + 0.5 * scale * pw
        ymin, ymax = cy - 0.5 * scale * ph, cy + 0.5 * scale * ph

    def to_px(x, y):
        u = px0 + (x - xmin) / (xmax - xmin) * (px1 - px0)
        v = py1 - (y - ymin) / (ymax - ymin) * (py1 - py0)
        return (int(round(u)), int(round(v)))

    # Grid lines & ticks
    for k in range(5):
        frac = k / 4.0
        gx = int(round(px0 + frac * (px1 - px0)))
        gy = int(round(py1 - frac * (py1 - py0)))
        draw.line([(gx, py0), (gx, py1)], fill=(235, 238, 244), width=1)
        draw.line([(px0, gy), (px1, gy)], fill=(235, 238, 244), width=1)
        xv = xmin + frac * (xmax - xmin)
        yv = ymin + frac * (ymax - ymin)
        draw.text((gx - 18, py1 + 6), f"{xv:.0f}", fill=(80, 85, 95))
        draw.text((x0 + 6, gy - 6), f"{yv:.0f}", fill=(80, 85, 95))

    if xs_ref is not None and ys_ref is not None and len(xs_ref) > 1:
        pts = [to_px(x, y) for x, y in zip(xs_ref[::3], ys_ref[::3])]
        draw.line(pts, fill=ref_color, width=2)

    if len(xs) > 1:
        pts = [to_px(x, y) for x, y in zip(xs[::2], ys[::2])]
        draw.line(pts, fill=color, width=3)
        # Start (green) and end (red) markers
        sx, sy = to_px(xs[0], ys[0])
        ex, ey = to_px(xs[-1], ys[-1])
        draw.ellipse([sx - 6, sy - 6, sx + 6, sy + 6], fill=(30, 175, 75), outline=(255, 255, 255))
        draw.ellipse([ex - 6, ey - 6, ex + 6, ey + 6], fill=(225, 45, 55), outline=(255, 255, 255))

    draw.text((x0 + 12, y0 + 10), title, fill=(25, 30, 40))
    draw.text(((px0 + px1) // 2 - 25, y1 - 16), xlabel, fill=(70, 75, 85))
    draw.text((x0 + 6, y0 + 22), ylabel, fill=(70, 75, 85))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("traj_new", help="Optimized TUM trajectory")
    ap.add_argument("out_png", help="Output PNG path")
    ap.add_argument("--traj-old", default=None, help="Optional baseline TUM trajectory")
    ap.add_argument("--title", default="Trajectory", help="Plot title prefix")
    args = ap.parse_args()

    d = np.loadtxt(args.traj_new)
    t = d[:, 0] - d[0, 0]
    p = d[:, 1:4]
    dt = np.maximum(np.diff(t), 1e-3)
    spd = np.linalg.norm(np.diff(p, axis=0), axis=1) / dt
    # Smooth speed over 5 frames
    spd_s = np.convolve(spd, np.ones(5) / 5.0, mode="same")

    p_old = t_old = None
    if args.traj_old:
        d_old = np.loadtxt(args.traj_old)
        t_old = d_old[:, 0] - d_old[0, 0]
        p_old = d_old[:, 1:4]

    img = Image.new("RGB", (1400, 900), (242, 244, 248))
    draw_panel(img, (20, 20, 720, 880), p[:, 0], p[:, 1], (25, 110, 220),
               f"{args.title} Top-Down X-Y (start=green, end=red)",
               "X (m)", "Y (m)", equal_aspect=True)
    draw_panel(img, (740, 20, 1380, 440), t, p[:, 2], (25, 110, 220),
               f"Elevation Z vs Time | End Z={p[-1,2]:.1f} m",
               "Time (s)", "Z (m)", xs_ref=t_old, ys_ref=(p_old[:, 2] if p_old is not None else None))
    draw_panel(img, (740, 460, 1380, 880), t[:-1], spd_s, (220, 95, 25),
               f"Estimated Speed vs Time | Max={np.max(spd_s):.1f} m/s ({np.max(spd_s)*3.6:.1f} km/h)",
               "Time (s)", "Speed (m/s)")
    img.save(args.out_png)
    print(f"Saved plot to {args.out_png}")


if __name__ == "__main__":
    main()
