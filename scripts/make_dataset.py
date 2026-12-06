"""Generates a synthetic "traffic camera" input stream for background subtraction.

A static background (road with lanes, side walk, buildings, texture) is rendered once;
every frame then draws cars moving along the lanes at different speeds, plus small
per-frame sensor noise, so the true background is the static scene and the foreground
is the cars.

usage: python scripts/make_dataset.py OUT_DIR [--width 640] [--height 480] [--frames 60] [--seed 1] [--new-frames K]
"""
import argparse
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def make_background(w, h, rng):
    img = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(img)
    s = w / 640.0
    road_top, road_bot = int(0.30 * h), int(0.90 * h)
    # sky / buildings area
    d.rectangle([0, 0, w, road_top], fill=170)
    x = 0
    while x < w:
        bw = int(rng.integers(40, 110) * s)
        bh = int(rng.integers(int(0.08 * h), int(0.27 * h)))
        d.rectangle([x, road_top - bh, x + bw, road_top], fill=int(rng.integers(90, 200)))
        for wx in range(x + int(6 * s), x + bw - int(8 * s), max(1, int(14 * s))):
            for wy in range(road_top - bh + int(6 * s), road_top - int(8 * s), max(1, int(16 * s))):
                d.rectangle([wx, wy, wx + int(6 * s), wy + int(8 * s)], fill=int(rng.integers(30, 90)))
        x += bw + int(rng.integers(2, 12) * s)
    # road + sidewalk
    d.rectangle([0, road_top, w, road_bot], fill=95)
    d.rectangle([0, road_bot, w, h], fill=140)
    lanes = 4
    lane_h = (road_bot - road_top) / lanes
    for i in range(1, lanes):
        y = int(road_top + i * lane_h)
        for x in range(0, w, int(40 * s)):
            d.rectangle([x, y - max(1, int(2 * s)), x + int(22 * s), y + max(1, int(2 * s))], fill=230)
    arr = np.asarray(img.filter(ImageFilter.GaussianBlur(0.8)), dtype=np.float32)
    arr += rng.normal(0, 6, arr.shape)  # static texture (asphalt grain etc.)
    lane_centers = [road_top + (i + 0.5) * lane_h for i in range(lanes)]
    return np.clip(arr, 0, 255), lane_centers, lane_h


def make_cars(w, lane_centers, lane_h, rng, frames):
    cars = []
    for li, cy in enumerate(lane_centers):
        direction = 1 if li < 2 else -1
        speed = rng.uniform(0.012, 0.03) * w  # pixels per frame
        n = int(rng.integers(2, 4))
        for _ in range(n):
            cars.append(dict(
                y=cy, dir=direction, speed=speed * rng.uniform(0.85, 1.15),
                x0=rng.uniform(0, w), length=rng.uniform(0.09, 0.15) * w,
                height=lane_h * rng.uniform(0.5, 0.7), shade=int(rng.choice([20, 40, 220, 245, 200, 60])),
            ))
    return cars


def render(bg, cars, t, rng):
    h, w = bg.shape
    img = Image.fromarray(bg.astype(np.uint8))
    d = ImageDraw.Draw(img)
    for c in cars:
        span = w + c["length"]
        x = (c["x0"] + c["dir"] * c["speed"] * t) % span - c["length"]
        x0, x1 = x, x + c["length"]
        y0, y1 = c["y"] - c["height"] / 2, c["y"] + c["height"] / 2
        d.rectangle([x0, y0, x1, y1], fill=c["shade"])
        win = 255 - c["shade"] if abs(c["shade"] - 128) > 60 else 30
        wl = c["length"] * 0.25
        wx = x0 + c["length"] * (0.55 if c["dir"] > 0 else 0.2)
        d.rectangle([wx, y0 + c["height"] * 0.15, wx + wl, y1 - c["height"] * 0.15], fill=win)
    arr = np.asarray(img, dtype=np.float32) + rng.normal(0, 3, (h, w))  # sensor noise per frame
    return np.clip(arr, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--new-frames", type=int, default=0,
                    help="also write this many later frames of the same scene to OUT_DIR_new "
                         "(new input frames that are not part of the background average)")
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out_dir, exist_ok=True)
    bg, lanes, lane_h = make_background(a.width, a.height, rng)
    cars = make_cars(a.width, lanes, lane_h, rng, a.frames)
    for t in range(a.frames):
        Image.fromarray(render(bg, cars, t, rng)).save(os.path.join(a.out_dir, "frame_%05d.png" % t))
    Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8)).save(os.path.join(a.out_dir, "..", os.path.basename(os.path.normpath(a.out_dir)) + "_true_background.png"))
    print("wrote %d frames of %dx%d to %s" % (a.frames, a.width, a.height, a.out_dir))
    if a.new_frames > 0:
        new_dir = os.path.normpath(a.out_dir) + "_new"
        os.makedirs(new_dir, exist_ok=True)
        for t in range(a.frames, a.frames + a.new_frames):  # the scene continues after the input stream
            Image.fromarray(render(bg, cars, t, rng)).save(os.path.join(new_dir, "new_%05d.png" % t))
        print("wrote %d new frames to %s" % (a.new_frames, new_dir))


if __name__ == "__main__":
    main()
