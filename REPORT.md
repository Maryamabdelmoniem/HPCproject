<!-- titlepage -->

![Faculty of Engineering - Ain Shams University](assets/ain_shams_logo.png)

**Faculty of Engineering – Ain Shams University**

**High Performance Computing**

# Project #3: Parallel Background Subtraction

Sequential, OpenMP and MPI implementations

**Team members**

| Name | ID |
|---|---|
| Maryam Mohamed | 23P0056 |
| Toka El Sayed | 23P0044 |
| Jana Mohamed | 23P0050 |
| Carol Eid | 23P0333 |
| Lujayn Mohamed | 23P0187 |

December 2026

<!-- /titlepage -->
<!-- pagebreak -->

## 1. Problem description

Background subtraction separates moving objects (foreground) from a static scene. It works only
when the camera is fixed and the scene changes little apart from the moving objects.

Given an input stream of M frames I₁ … I_M of size W × H:

1. **Estimated background**: the per-pixel mean of the stream

   B(x, y) = (1/M) · Σₖ Iₖ(x, y)

2. **Foreground mask**: a pixel is foreground when it differs from the background by more than
   a threshold TH. The absolute value is needed because an object can be brighter or darker than the background.

   Xₖ(x, y) = 255 if |Iₖ(x, y) − B(x, y)| > TH, otherwise 0

**Inputs:** a folder of same-sized frames (PNG/JPG/BMP, colour frames are converted to grayscale),
the threshold TH and, optionally, a folder of **new input frames** (`--new DIR`).  
**Outputs:** `background.png` and one mask `mask_<frame>.png` per frame. With `--new`, the masks
are computed for the new frames against the background of the input stream, as in the project
statement (X_new = |B − new_frame| > TH). Without it, every input frame is segmented.

Every output pixel depends only on the same (x, y) position across frames, so the work splits
naturally across pixels or across frames. The only step that combines data is the sum over frames
in step 1, which is a **reduction**.

## 2. Implementation

All three versions are C++17 (MSVC). They share one header, `src/common.h`, which holds:

- image reading/writing (stb_image / stb_image_write),
- the two per-pixel kernels, so every version runs exactly the same arithmetic,
- timing and reporting.

**Exact integer test.** The mask test is evaluated in integers, which avoids floating-point rounding:

   |I − sum/M| > TH  ⇔  |I·M − sum| > TH·M

As a result, the sequential, OpenMP and MPI versions produce **byte-identical** outputs for any
number of workers (checked by `scripts/verify.py`). Both kernels are written branch-free, so the
compiler vectorizes them (SIMD).

```cpp
// sum[i] += frame[i]
static void accumulate(uint32_t* sum, const uint8_t* frame, ptrdiff_t n);

// mask[i] = |frame[i]*M - sum[i]| > TH*M ? 255 : 0 ; returns #foreground pixels
static long long foreground(uint8_t* mask, const uint8_t* frame, const uint32_t* sum,
                            int M, int TH, ptrdiff_t n);
```

Each program reports four phases separately:

| Phase | What it does |
|---|---|
| load | read and decode the frames |
| background | sum over the frames (B = sum / M) |
| mask | threshold every frame |
| save | encode the PNGs |

The number of threads or processes and the input size are both set at run time.

### 2.1 Sequential (`src/bgsub_seq.cpp`)

1. Load all M frames into one contiguous buffer.
2. For each frame, `accumulate` it into `sum`. The frame-outer loop order keeps memory access contiguous.
3. For each frame, run `foreground` to produce its mask.
4. Save the background and the masks.

With `--new DIR`, the new frames are loaded into a second buffer and step 3 runs on them instead.

### 2.2 OpenMP (`src/bgsub_omp.cpp`): shared memory

The thread count is given with `-n`.

| Phase | Strategy |
|---|---|
| load | `#pragma omp parallel for schedule(dynamic)` over frames. PNG decoding is CPU-heavy and frames are independent. |
| background | **Spatial decomposition.** The W·H pixels are split into T contiguous slices, one per thread. Each thread accumulates *its own slice* of every frame. No two threads write the same `sum[i]`, so the reduction needs no locks, atomics or private copies, and each slice of `sum` stays in its owner's cache. |
| mask | Same slices. A `reduction(+:fg)` counts the foreground pixels. |
| save | `parallel for schedule(dynamic)` over frames. Each PNG is encoded independently. |
| new frames (`--new`) | Loaded in the same parallel loop as the input frames, then segmented with the same pixel slices. |

```cpp
#pragma omp parallel
{
    ptrdiff_t lo, hi;
    block_range(N, omp_get_num_threads(), omp_get_thread_num(), lo, hi);
    for (int k = 0; k < M; ++k)
        accumulate(&sum[lo], &frames[(size_t)k * N + lo], hi - lo);
}
```

### 2.3 MPI (`src/bgsub_mpi.cpp`): distributed memory

The process count is given with `mpiexec -n P`. The version uses **temporal decomposition**:

1. Rank 0 reads the image size and broadcasts M, W, H (`MPI_Bcast`).
2. The M frames are split into P contiguous blocks whose sizes differ by at most 1. Each rank
   **loads only its own frames from disk**, so no raw image data is ever sent between processes.
3. Each rank accumulates a partial per-pixel sum of its frames.
4. `MPI_Allreduce(MPI_SUM)` adds the partial sums. Every rank then holds the global sum, which is
   the background. This is the only large message: W·H 32-bit integers (8 MB at 1080p).
5. Each rank computes the masks of its own frames and writes them itself. Rank 0 also writes the
   background. `MPI_Reduce` collects the foreground count.
6. With `--new DIR`, the new frames are block-distributed across the ranks in the same way. After
   the `Allreduce`, every rank already holds B, so it segments its share of new frames with no
   further communication.

```cpp
for (int k = 0; k < count; ++k) accumulate(local_sum.data(), &frames[(size_t)k * N], N);
MPI_Allreduce(local_sum.data(), sum.data(), N, MPI_UNSIGNED, MPI_SUM, MPI_COMM_WORLD);
for (int k = 0; k < count; ++k)
    fg_local += foreground(&masks[k * N], &frames[k * N], sum.data(), M, TH, N);
```

This decomposition fits the problem because a frame is the unit of input and output: it is read
from one file and written to one file. Communication is independent of the number of frames. It
works for any P, including P > M; ranks with no frames contribute zeros.

## 3. Input and output

### 3.1 Sample runs

The three programs run on the same input: 60 frames of 640×480 with TH = 40. All three report the
same foreground ratio (9.02%) and write identical images.

**Sequential:**

![sequential run](results/screenshots/run_seq.png)

**OpenMP, 8 threads:**

![OpenMP run](results/screenshots/run_omp.png)

**MPI, 4 processes:**

![MPI run](results/screenshots/run_mpi.png)

These single runs include writing all 61 output PNGs ("save"), which the parallel versions also
split across workers. On this small input the total time drops from 1.21 s (sequential) to
0.23 s (OpenMP) and 0.27 s (MPI). Section 4 gives the systematic timing comparison.

### 3.2 Output images

![input and output](results/fig_input_output.png)

The figure shows a 640×480, 60-frame stream with TH = 40. The estimated background contains faint
"ghost" streaks along the lanes. These are the cars averaged into the mean. This is the known
weakness of mean filtering: the more traffic, the more the background is contaminated.

**New input frames.** The background is built from the 60 input frames. The masks below are for
10 later frames of the same scene that were *not* in the average (`--new`):

![new frames](results/fig_new_frames.png)

**Effect of the threshold**

![thresholds](results/fig_thresholds.png)

| TH | Result |
|---|---|
| 25 | Picks up noise and the ghost streaks. |
| 50 | Gives clean car silhouettes. |
| 100 | Starts losing the parts of the cars whose grey level is close to the road. |
| 200 | Removes almost everything. |

TH ≈ 40–50 works best for this data.

## 4. Performance comparison

**Test machine:** Intel Core i7-1165G7 (4 cores / 8 hardware threads, 12 MB L3), 16 GB RAM,
Windows 11, MSVC 19.43 `/O2`, MS-MPI 10.1.

**Inputs:** 100 frames at 320×240, 640×480, 1280×720 and 1920×1080, run with 1, 2, 4 and 8
threads/processes. Each configuration was run 5 times and the median is reported. Output saving
was disabled (`--no-save`) so that disk writes do not dominate. Each dataset was read once before
timing so every version starts with a warm file cache. On this laptop, repeated runs of the same
configuration vary by roughly ±20% (power management, background processes), so small differences
between neighbouring entries are not significant; the trends are.

Full table: [results/bench_summary.md](results/bench_summary.md). Raw data:
[results/bench_raw.csv](results/bench_raw.csv).

### 4.1 Results for the largest input (1920×1080, 100 frames)

| Version | Workers | Load (s) | Compute (s) | Load + compute (s) | Speedup (compute) | Speedup (load + compute) |
|---|---|---|---|---|---|---|
| Sequential | 1 | 2.731 | 0.187 | 2.918 | 1.00× | 1.00× |
| OpenMP | 2 | 1.347 | 0.126 | 1.473 | 1.48× | 1.98× |
| OpenMP | 4 | 1.138 | 0.147 | 1.285 | 1.27× | 2.27× |
| OpenMP | 8 | 0.676 | 0.106 | 0.781 | 1.77× | **3.74×** |
| MPI | 2 | 1.526 | 0.131 | 1.658 | 1.42× | 1.76× |
| MPI | 4 | 1.156 | 0.133 | 1.288 | 1.41× | 2.27× |
| MPI | 8 | 0.903 | 0.173 | 1.077 | 1.08× | 2.71× |

![speedup end to end](results/chart_speedup_e2e.png)

![compute time](results/chart_compute_time.png)

![load time](results/chart_load_time.png)

![time vs size](results/chart_time_vs_size.png)

### 4.2 Analysis

- **Both parallel versions beat the sequential one at every size.** At 1080p, OpenMP processes
  the stream 3.7× faster and MPI 2.7× faster with 8 workers. The gap to the sequential version
  grows with the image size (see the time-vs-size chart).
- **Loading (PNG decoding) is the largest phase (over 90% of the sequential time) and the one
  that scales best.** It is CPU-bound and every frame is independent: with 8 workers OpenMP loads
  4.0× faster and MPI 3.0× faster. Only 4 of the 8 workers are real cores; the other 4 are
  hyper-threads sharing a core's execution units, so the gain per extra worker drops beyond 4.
- **The compute phase is memory-bound and stops scaling at about 1.5–2.5×.** Each pixel costs only a few
  integer operations, but it must be read from RAM: about 200 MB of frames twice, plus 200 MB of
  masks written, per run at 1080p. With SIMD, one core already does the arithmetic faster than
  memory can deliver it. Two cores nearly saturate the memory bandwidth of this laptop, and more
  threads only share the same bandwidth. This is the expected behaviour of a low-arithmetic-intensity
  kernel. The phase is also short (0.19 s sequential at 1080p), so thread start-up and run-to-run
  noise are a visible fraction of it.
- **OpenMP vs MPI.** On one machine OpenMP wins because the threads share one copy of the
  background and need no communication. MPI pays three extra costs:
  1. the `MPI_Allreduce` of the W·H sums (8 MB at 1080p),
  2. the synchronisation barriers between phases,
  3. a separate process, with its own memory and start-up, for each rank.

  This is visible in the compute time at 4–8 processes, where the communication is a large
  fraction of a phase that takes only 0.1–0.2 s. MPI's advantage is that it **scales across
  machines**. Each node reads only its own frames, and the communication volume does not grow with
  the number of frames, so on a cluster with more nodes and more total memory bandwidth it would
  keep scaling where OpenMP cannot.
- **Small inputs (320×240)** take a few milliseconds in total. Thread and process overheads are of
  the same order, so speedups there are small and noisy.
- **Correctness:** `scripts/verify.py` runs 1, 7 and 60 frames, with and without `--new`, using
  1, 2, 3 and 8 workers per version. The test covers uneven splits and more workers than frames.
  Every output file is identical to the sequential output. In `--new` mode, the sequential masks
  are also checked against an independent NumPy implementation of the formula.

## 5. Conclusion

- Background subtraction by mean filtering is **embarrassingly parallel** except for one reduction
  (the per-pixel sum). Both OpenMP and MPI parallelise it without changing the results.
- **OpenMP** is the better choice on a single multi-core machine: 3.7× faster end to end on
  4 cores / 8 threads, with simple code and no communication.
- **MPI** reached 2.7× on the same machine. It is limited by communication and synchronisation
  overhead, but it is the only option that scales beyond one machine. Its frame decomposition
  needs a single `Allreduce`, whatever the number of frames.
- The arithmetic phase is memory-bandwidth-bound, so beyond about 2 cores its speedup comes from
  more memory bandwidth (more sockets or nodes), not more threads. The I/O and decoding phase
  dominates the run time and benefits most from parallelism.
- Mean filtering is a simple background model. Moving objects leave ghost trails in the
  background, and the threshold must be tuned to the scene; TH ≈ 40–50 worked best here.
