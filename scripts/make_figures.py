"""Builds the input/output figures for the report using the sequential program.

  results/fig_input_output.png   input frames | estimated background | foreground mask
  results/fig_thresholds.png     the same frame's mask for TH = 25, 50, 100, 200

usage: python scripts/make_figures.py [INPUT_DIR] [--frame INDEX]
"""
import argparse
import glob
import os
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from benchmark import BIN, RESULTS, ROOT  # noqa: E402

INK = "#191919"


def run_seq(inp, out, th):
    subprocess.check_call([os.path.join(BIN, "bgsub_seq.exe"), inp, out, "-t", str(th)], stdout=subprocess.DEVNULL)


def show(ax, img, title):
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    ax.set_title(title, color=INK, fontsize=11)
    ax.axis("off")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input_dir", nargs="?", default=os.path.join(ROOT, "data", "demo_640x480"))
    ap.add_argument("--frame", type=int, default=30)
    ap.add_argument("--threshold", type=int, default=40)
    a = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    frames = sorted(glob.glob(os.path.join(a.input_dir, "*.png")) + glob.glob(os.path.join(a.input_dir, "*.jpg")))
    stem = os.path.splitext(os.path.basename(frames[a.frame]))[0]

    out = os.path.join(ROOT, "out", "figures_th%d" % a.threshold)
    run_seq(a.input_dir, out, a.threshold)
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.6))
    show(ax[0], Image.open(frames[0]).convert("L"), "Input frame 1 (of %d)" % len(frames))
    show(ax[1], Image.open(frames[a.frame]).convert("L"), "Input frame %d" % (a.frame + 1))
    show(ax[2], Image.open(os.path.join(out, "background.png")), "Estimated background (mean of %d)" % len(frames))
    show(ax[3], Image.open(os.path.join(out, "mask_%s.png" % stem)), "Foreground mask, frame %d (TH=%d)" % (a.frame + 1, a.threshold))
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "fig_input_output.png"), dpi=110)
    plt.close(fig)

    ths = [25, 50, 100, 200]
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.6))
    for i, th in enumerate(ths):
        o = os.path.join(ROOT, "out", "figures_th%d" % th)
        run_seq(a.input_dir, o, th)
        show(ax[i], Image.open(os.path.join(o, "mask_%s.png" % stem)), "TH = %d" % th)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "fig_thresholds.png"), dpi=110)
    plt.close(fig)
    # new input frames (not part of the background average), if <input_dir>_new exists
    new_dir = os.path.normpath(a.input_dir) + "_new"
    new_frames = sorted(glob.glob(os.path.join(new_dir, "*.png")))
    if new_frames:
        o = os.path.join(ROOT, "out", "figures_new")
        subprocess.check_call([os.path.join(BIN, "bgsub_seq.exe"), a.input_dir, o, "-t", str(a.threshold),
                               "--new", new_dir], stdout=subprocess.DEVNULL)
        picks = [new_frames[0], new_frames[-1]]
        fig, ax = plt.subplots(1, 5, figsize=(20, 3.6))
        show(ax[0], Image.open(os.path.join(o, "background.png")), "Background B (mean of %d input frames)" % len(frames))
        for i, f in enumerate(picks):
            stem = os.path.splitext(os.path.basename(f))[0]
            show(ax[1 + 2 * i], Image.open(f).convert("L"), "New frame %s" % stem)
            show(ax[2 + 2 * i], Image.open(os.path.join(o, "mask_%s.png" % stem)), "|B - new| > %d" % a.threshold)
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS, "fig_new_frames.png"), dpi=110)
        plt.close(fig)
        print("wrote results/fig_new_frames.png")
    print("wrote results/fig_input_output.png and results/fig_thresholds.png")


if __name__ == "__main__":
    main()
