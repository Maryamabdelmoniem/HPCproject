# Parallel Background Subtraction (Mean Filtering)

Separates moving objects from a static scene. Given an input stream of M frames:

1. **Background** `B(x,y) = (1/M) * Σ_k I_k(x,y)` (per-pixel mean of all frames)
2. **Foreground mask** `X_k(x,y) = 255 if |I_k(x,y) − B(x,y)| > TH else 0`

With `--new DIR`, the background is still built from the input frames, but the masks are computed
for the **new frames** in `DIR` (`X_new = |B − new_frame| > TH`), frames that were not part of
the average. Without it, every input frame gets a mask.

Three implementations share the same per-pixel kernels (`src/common.h`) and produce
byte-identical outputs:

| Program | Model | Parallelisation |
|---|---|---|
| `bin/bgsub_seq.exe` | Sequential | — |
| `bin/bgsub_omp.exe` | OpenMP (shared memory) | pixel slices per thread; frames loaded/saved in parallel |
| `bin/bgsub_mpi.exe` | MPI (distributed memory) | frames split across processes; one `MPI_Allreduce` of the per-pixel sums |

## Layout

```
src/            bgsub_seq.cpp, bgsub_omp.cpp, bgsub_mpi.cpp, common.h (I/O, kernels, timing)
third_party/    stb_image.h, stb_image_write.h (public-domain PNG/JPG/BMP reader & writer)
scripts/        make_dataset.py  - synthetic traffic-camera frames of any size / length
                verify.py        - checks all versions give identical outputs
                benchmark.py     - times every version over sizes x worker counts
                plot_results.py  - charts from the benchmark summary
                make_figures.py  - input/output and threshold figures for the report
data/           input streams (demo_640x480 is the demo; bench_* are generated)
results/        benchmark tables, charts and figures
```

## Requirements (Windows)

- Visual Studio 2022 with the C++ workload (MSVC; OpenMP via `/openmp`)
- Microsoft MPI runtime **and** SDK: `winget install Microsoft.msmpi` and `winget install Microsoft.msmpisdk`
  (open a new terminal afterwards so `MSMPI_INC` / `MSMPI_LIB64` / `MSMPI_BIN` are set)
- Python 3 with numpy, Pillow, matplotlib (only for the scripts)

## Build

```bat
build.bat
```

## Run

```bat
:: sequential
bin\bgsub_seq.exe data\demo_640x480 out\seq -t 40

:: OpenMP with 8 threads
bin\bgsub_omp.exe data\demo_640x480 out\omp -t 40 -n 8

:: MPI with 4 processes
mpiexec -n 4 bin\bgsub_mpi.exe data\demo_640x480 out\mpi -t 40

:: background from the 60 input frames, masks for the new frames (works with all three)
bin\bgsub_omp.exe data\demo_640x480 out\new -t 40 -n 8 --new data\demo_640x480_new
```

Each run writes `background.png` and `mask_<frame>.png` for every frame to the output folder and
prints the time of each phase (load / background / mask / save). The input can be any folder of
same-sized PNG / JPG / BMP / TGA / PGM frames (colour frames are converted to grayscale); frames
are taken in file-name order.

Options: `--new DIR` masks for the new frames in DIR · `-t TH` threshold (default 50) · `-n N` OpenMP threads · `-m N` use only the first N frames ·
`--no-save` skip writing images · `--last-mask-only` · `--csv FILE` append a timing row.

To use your own video, extract its frames first, e.g. `ffmpeg -i video.mp4 data\myvideo\f_%05d.png`.

## Reproduce the results

```bat
python scripts\make_dataset.py data\demo_640x480 --frames 60 --new-frames 10
python scripts\verify.py
python scripts\benchmark.py --frames 100 --repeats 3
python scripts\make_figures.py
```
