"""Benchmarks the sequential, OpenMP and MPI versions over several input sizes and
worker counts, then writes a CSV, a markdown summary table and charts to results/.

usage: python scripts/benchmark.py [--sizes 320x240,640x480,1280x720,1920x1080]
                                   [--frames 100] [--workers 1,2,4,8] [--repeats 3]
                                   [--threshold 50] [--no-mpi]

Missing datasets are generated with make_dataset.py into data/bench_<W>x<H>/.
Each configuration is run --repeats times and the median is reported.
Each dataset is read once untimed first (warm file cache) so no version is penalised.
Times come from the programs themselves (load / background / mask phases, outputs
not saved), so process start-up is excluded.
"""
import argparse
import csv
import os
import shutil
import statistics
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "bin")
RESULTS = os.path.join(ROOT, "results")
PHASES = ["load", "background", "mask", "compute", "total"]


def find_mpiexec():
    cands = [shutil.which("mpiexec")]
    if os.environ.get("MSMPI_BIN"):
        cands.append(os.path.join(os.environ["MSMPI_BIN"], "mpiexec.exe"))
    cands.append(r"C:\Program Files\Microsoft MPI\Bin\mpiexec.exe")
    for c in cands:
        if c and os.path.exists(c):
            return c
    return None


def ensure_dataset(w, h, frames):
    d = os.path.join(ROOT, "data", "bench_%dx%d" % (w, h))
    have = len([f for f in os.listdir(d) if f.endswith(".png")]) if os.path.isdir(d) else 0
    if have < frames:
        print("generating %d frames of %dx%d ..." % (frames, w, h), flush=True)
        subprocess.check_call([sys.executable, os.path.join(ROOT, "scripts", "make_dataset.py"), d,
                               "--width", str(w), "--height", str(h), "--frames", str(frames)])
    return d


def run(cmd, csv_path):
    """Runs one configuration; the program appends its timing row to csv_path."""
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("failed: %s\n%s%s" % (" ".join(cmd), r.stdout, r.stderr))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", default="320x240,640x480,1280x720,1920x1080")
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--workers", default="1,2,4,8")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--threshold", type=int, default=50)
    ap.add_argument("--no-mpi", action="store_true")
    a = ap.parse_args()

    sizes = [tuple(int(v) for v in s.lower().split("x")) for s in a.sizes.split(",")]
    workers = [int(v) for v in a.workers.split(",")]
    exe = lambda name: os.path.join(BIN, name + ".exe")
    mpiexec = None if a.no_mpi else find_mpiexec()
    use_mpi = mpiexec is not None and os.path.exists(exe("bgsub_mpi"))
    if not a.no_mpi and not use_mpi:
        print("NOTE: MPI not available (mpiexec or bin/bgsub_mpi.exe missing) - skipping MPI runs.")

    os.makedirs(RESULTS, exist_ok=True)
    raw = os.path.join(RESULTS, "bench_raw.csv")
    if os.path.exists(raw):
        os.remove(raw)
    common = ["--no-save", "-t", str(a.threshold), "-m", str(a.frames), "--csv", raw]

    for (w, h) in sizes:
        d = ensure_dataset(w, h, a.frames)
        out = os.path.join(RESULTS, "tmp_out")
        jobs = [("seq", 1, [exe("bgsub_seq"), d, out] + common)]
        for n in workers:
            jobs.append(("omp", n, [exe("bgsub_omp"), d, out, "-n", str(n)] + common))
            if use_mpi:
                jobs.append(("mpi", n, [mpiexec, "-n", str(n), exe("bgsub_mpi"), d, out] + common))
        # untimed warm-up: the first read of freshly written files is much slower (OS file
        # cache / antivirus scan), which would unfairly penalise whichever version runs first
        subprocess.run([exe("bgsub_seq"), d, out, "--no-save", "-m", str(a.frames)], capture_output=True)
        for rep in range(a.repeats):
            for name, n, cmd in jobs:
                print("  %dx%d  %-3s  workers=%d  run %d/%d" % (w, h, name, n, rep + 1, a.repeats), flush=True)
                run(cmd, raw)

    # ---- aggregate: median over repeats -------------------------------------------
    rows = list(csv.DictReader(open(raw)))
    groups = {}
    for r in rows:
        key = (r["version"], int(r["workers"]), int(r["width"]), int(r["height"]), int(r["frames"]))
        groups.setdefault(key, []).append(r)
    summary = []
    for key, rs in sorted(groups.items(), key=lambda kv: (kv[0][2] * kv[0][3], kv[0][0], kv[0][1])):
        s = dict(version=key[0], workers=key[1], width=key[2], height=key[3], frames=key[4])
        for p in PHASES:
            s[p] = statistics.median(float(r[p]) for r in rs)
        s["fg_ratio"] = float(rs[0]["fg_ratio"])
        summary.append(s)
    seq = {(s["width"], s["height"]): s for s in summary if s["version"] == "seq"}
    for s in summary:
        b = seq[(s["width"], s["height"])]
        s["speedup_compute"] = b["compute"] / s["compute"] if s["compute"] > 0 else float("nan")
        s["speedup_e2e"] = (b["load"] + b["compute"]) / (s["load"] + s["compute"])
        s["efficiency_compute"] = s["speedup_compute"] / s["workers"]

    fields = ["version", "workers", "width", "height", "frames"] + PHASES + \
             ["speedup_compute", "speedup_e2e", "efficiency_compute", "fg_ratio"]
    with open(os.path.join(RESULTS, "bench_summary.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(summary)
    write_markdown(summary, os.path.join(RESULTS, "bench_summary.md"))
    shutil.rmtree(os.path.join(RESULTS, "tmp_out"), ignore_errors=True)

    try:
        import plot_results
        plot_results.plot(os.path.join(RESULTS, "bench_summary.csv"), RESULTS)
    except ImportError as e:
        print("matplotlib not available, skipping charts:", e)
    print("\nwrote results/bench_raw.csv, results/bench_summary.csv, results/bench_summary.md and charts")


def write_markdown(summary, path):
    with open(path, "w") as f:
        f.write("| size | frames | version | workers | load (s) | background (s) | mask (s) | compute (s) | "
                "load+compute (s) | speedup (compute) | speedup (load+compute) |\n")
        f.write("|---|---|---|---|---|---|---|---|---|---|---|\n")
        for s in summary:
            f.write("| %dx%d | %d | %s | %d | %.4f | %.4f | %.4f | %.4f | %.4f | %.2fx | %.2fx |\n" % (
                s["width"], s["height"], s["frames"], s["version"], s["workers"], s["load"], s["background"],
                s["mask"], s["compute"], s["load"] + s["compute"], s["speedup_compute"], s["speedup_e2e"]))
    print(open(path).read())


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    main()
