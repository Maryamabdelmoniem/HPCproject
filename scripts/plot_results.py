"""Draws the report charts from results/bench_summary.csv.

usage: python scripts/plot_results.py [results/bench_summary.csv] [results]
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# fixed categorical order (never cycled): seq = slot 1, omp = slot 2, mpi = slot 3
COLORS = {"seq": "#257de0", "omp": "#f47230", "mpi": "#00b894"}
LABELS = {"seq": "Sequential", "omp": "OpenMP", "mpi": "MPI"}
MARKERS = {"seq": "o", "omp": "s", "mpi": "^"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.titlecolor": INK, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.labelcolor": INK2, "figure.dpi": 130,
})


def load(path):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        for k in r:
            if k != "version":
                r[k] = float(r[k])
    return rows


def sizes_of(rows):
    return sorted({(int(r["width"]), int(r["height"])) for r in rows}, key=lambda s: s[0] * s[1])


def pick(rows, version, size):
    rs = [r for r in rows if r["version"] == version and (int(r["width"]), int(r["height"])) == size]
    return sorted(rs, key=lambda r: r["workers"])


def line(ax, xs, ys, v, label_last=True):
    ax.plot(xs, ys, color=COLORS[v], lw=2, marker=MARKERS[v], ms=6, mec="white", mew=1.5, label=LABELS[v])
    if label_last and xs:
        ax.annotate(LABELS[v], (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", color=INK, fontsize=9)


def plot_times(rows, out, metric, title, fname):
    sizes = sizes_of(rows)
    fig, axes = plt.subplots(1, len(sizes), figsize=(3.6 * len(sizes), 3.4), squeeze=False)
    for ax, size in zip(axes[0], sizes):
        seq = pick(rows, "seq", size)
        workers = sorted({int(r["workers"]) for r in rows if r["version"] != "seq"}) or [1]
        if seq:
            ax.axhline(seq[0][metric], color=COLORS["seq"], lw=2, ls="--", label=LABELS["seq"])
        for v in ("omp", "mpi"):
            rs = pick(rows, v, size)
            if rs:
                line(ax, [int(r["workers"]) for r in rs], [r[metric] for r in rs], v, label_last=False)
        ax.set_xscale("log", base=2)
        ax.set_xticks(workers)
        ax.set_xticklabels([str(w) for w in workers])
        ax.set_ylim(bottom=0)
        ax.set_title("%dx%d" % size, fontsize=10)
        ax.set_xlabel("threads / processes")
    axes[0][0].set_ylabel("seconds (lower is better)")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", bbox_to_anchor=(0.97, 0.99), ncol=3)
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(os.path.join(out, fname))
    plt.close(fig)


def plot_speedup(rows, out, metric, title, fname):
    size = sizes_of(rows)[-1]  # largest input
    fig, ax = plt.subplots(figsize=(6, 4))
    workers = sorted({int(r["workers"]) for r in rows if r["version"] != "seq"})
    ax.plot(workers, workers, color=AXIS, lw=1.5, ls=":", label="ideal (linear)")
    ax.annotate("ideal", (workers[-1], workers[-1]), xytext=(6, 0), textcoords="offset points",
                va="center", color=INK2, fontsize=9)
    for v in ("omp", "mpi"):
        rs = pick(rows, v, size)
        if rs:
            line(ax, [int(r["workers"]) for r in rs], [r[metric] for r in rs], v)
    ax.axhline(1, color=COLORS["seq"], lw=2, ls="--", label="Sequential (1x)")
    ax.set_xticks(workers)
    ax.set_xlim(0.5, workers[-1] * 1.18)
    ax.set_ylim(0, max(workers) + 0.5)
    ax.set_xlabel("threads / processes")
    ax.set_ylabel("speedup over sequential")
    ax.set_title("%s  (%dx%d)" % (title, size[0], size[1]), loc="left", fontsize=12)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, fname))
    plt.close(fig)


def plot_vs_size(rows, out, fname):
    sizes = sizes_of(rows)
    wmax = max(int(r["workers"]) for r in rows)
    fig, ax = plt.subplots(figsize=(6, 4))
    xs = [w * h / 1e6 for (w, h) in sizes]
    for v in ("seq", "omp", "mpi"):
        ys = []
        for s in sizes:
            rs = pick(rows, v, s)
            rs = [r for r in rs if v == "seq" or int(r["workers"]) == wmax]
            ys.append(rs[0]["load"] + rs[0]["compute"] if rs else None)
        if all(y is not None for y in ys):
            line(ax, xs, ys, v)
    ax.set_xlabel("megapixels per frame")
    ax.set_ylabel("load + compute, seconds")
    ax.set_xlim(0, max(xs) * 1.2)
    ax.set_ylim(bottom=0)
    ax.set_title("Time vs input size  (parallel versions at %d workers)" % wmax, loc="left", fontsize=12)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, fname))
    plt.close(fig)


def plot(csv_path, out):
    rows = load(csv_path)
    plot_times(rows, out, "compute", "Compute time (background + mask)", "chart_compute_time.png")
    plot_times(rows, out, "load", "Load time (reading + decoding frames)", "chart_load_time.png")
    plot_speedup(rows, out, "speedup_compute", "Speedup, compute only", "chart_speedup_compute.png")
    plot_speedup(rows, out, "speedup_e2e", "Speedup, load + compute", "chart_speedup_e2e.png")
    plot_vs_size(rows, out, "chart_time_vs_size.png")
    print("charts written to", out)


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    plot(sys.argv[1] if len(sys.argv) > 1 else os.path.join(root, "results", "bench_summary.csv"),
         sys.argv[2] if len(sys.argv) > 2 else os.path.join(root, "results"))
