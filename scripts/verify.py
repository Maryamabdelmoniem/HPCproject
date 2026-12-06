"""Checks that the sequential, OpenMP and MPI versions produce byte-identical outputs
(background.png and every mask) for several worker counts and frame counts, including
uneven splits and more workers than frames.

usage: python scripts/verify.py [INPUT_DIR] [--threshold 40]
"""
import argparse
import glob
import hashlib
import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from benchmark import BIN, ROOT, find_mpiexec  # noqa: E402


def digest(folder):
    files = sorted(glob.glob(os.path.join(folder, "*.png")))
    return len(files), hashlib.sha256(b"".join(open(f, "rb").read() for f in files)).hexdigest()


def numpy_check(input_dir, new_dir, frames, th, out_dir):
    """Recomputes B = mean of the first `frames` input frames and X = |new - B| > TH with NumPy."""
    import numpy as np
    from PIL import Image
    load = lambda f: np.asarray(Image.open(f).convert("L"), dtype=np.float64)
    inputs = sorted(glob.glob(os.path.join(input_dir, "*.png")))[:frames]
    bg = np.mean([load(f) for f in inputs], axis=0)
    for f in sorted(glob.glob(os.path.join(new_dir, "*.png"))):
        expected = np.where(np.abs(load(f) - bg) > th, 255, 0)
        stem = os.path.splitext(os.path.basename(f))[0]
        got = np.asarray(Image.open(os.path.join(out_dir, "mask_%s.png" % stem)))
        if not np.array_equal(got, expected):
            return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input_dir", nargs="?", default=os.path.join(ROOT, "data", "demo_640x480"))
    ap.add_argument("--threshold", type=int, default=40)
    a = ap.parse_args()
    tmp = os.path.join(ROOT, "out", "verify")
    shutil.rmtree(tmp, ignore_errors=True)
    mpiexec = find_mpiexec()
    exe = lambda n: os.path.join(BIN, n + ".exe")

    # cases: (number of input frames, folder of new frames or None)
    cases = [(1, None), (7, None), (60, None)]
    new_dir = os.path.normpath(a.input_dir) + "_new"
    if os.path.isdir(new_dir):
        cases += [(7, new_dir), (60, new_dir)]
    else:
        print("(no %s folder: --new mode not checked; create it with make_dataset.py --new-frames)" % new_dir)

    ok = True
    for frames, new in cases:
        tag = "%d%s" % (frames, "_new" if new else "")
        label = "frames=%-3d%s" % (frames, " +new" if new else "     ")
        common = ["-t", str(a.threshold), "-m", str(frames)] + (["--new", new] if new else [])
        ref_dir = os.path.join(tmp, "seq_" + tag)
        subprocess.check_call([exe("bgsub_seq"), a.input_dir, ref_dir] + common, stdout=subprocess.DEVNULL)
        ref = digest(ref_dir)
        if new:  # independent check of the sequential result against a NumPy reference
            same = numpy_check(a.input_dir, new, frames, a.threshold, ref_dir)
            ok &= same
            print("%s seq vs NumPy reference  %s" % (label, "OK" if same else "MISMATCH"))
        runs = [("omp", n, [exe("bgsub_omp"), "-n", str(n)]) for n in (1, 2, 3, 8)]
        if mpiexec:
            runs += [("mpi", n, [mpiexec, "-n", str(n), exe("bgsub_mpi")]) for n in (1, 2, 3, 8)]
        for name, n, prefix in runs:
            out = os.path.join(tmp, "%s%d_%s" % (name, n, tag))
            subprocess.check_call(prefix + [a.input_dir, out] + common, stdout=subprocess.DEVNULL)
            got = digest(out)
            same = got == ref
            ok &= same
            print("%s %-3s workers=%d  files=%d  %s" % (label, name, n, got[0], "OK" if same else "MISMATCH"))
    if not mpiexec:
        print("(mpiexec not found: MPI not checked)")
    print("ALL IDENTICAL" if ok else "DIFFERENCES FOUND")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
