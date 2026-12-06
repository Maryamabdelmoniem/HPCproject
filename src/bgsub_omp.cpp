// bgsub_omp.cpp - OpenMP (shared memory) background subtraction (mean filtering).
//
// usage: bgsub_omp <input_dir> <output_dir> -n THREADS [-t TH] [-m MAX_FRAMES] [--new DIR] [--no-save] [--csv FILE]
//
// Parallel strategy
//   load       : frames are independent -> parallel for over frames (each thread decodes whole files).
//   background : spatial decomposition. The W*H pixels are split into T contiguous slices, one per
//                thread; each thread adds up ITS slice over all M frames. No two threads ever write
//                the same sum[i], so there are no races, locks or atomics, and each slice of sum[]
//                stays in the owning thread's cache while the frames stream through.
//   mask       : the same slices: each thread thresholds its slice of every frame; the foreground
//                pixel count is combined with a reduction.
//   save       : PNG encoding is independent per frame -> parallel for over frames.
#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "common.h"

#include <omp.h>

int main(int argc, char** argv) {
    Options opt = parse_args(argc, argv);
    omp_set_dynamic(0);
    omp_set_num_threads(opt.workers);  // dynamic number of threads, chosen at run time (-n)
    Timings t;
    double t_start = omp_get_wtime();

    // ---- input stream: M frames of W x H ---------------------------------------
    std::vector<std::string> files = list_frames(opt.input_dir, opt.max_frames);
    const int M = (int)files.size();
    if (M == 0) { std::fprintf(stderr, "no images found in %s\n", opt.input_dir.c_str()); return 1; }
    if (M > MAX_FRAMES) { std::fprintf(stderr, "at most %d frames supported\n", MAX_FRAMES); return 1; }
    int W = 0, H = 0;
    if (!image_size(files[0], W, H)) { std::fprintf(stderr, "cannot read %s\n", files[0].c_str()); return 1; }
    const ptrdiff_t N = (ptrdiff_t)W * H;

    // frames to segment: the new frames (--new DIR) or the input frames themselves
    const bool has_new = !opt.new_dir.empty();
    std::vector<std::string> mfiles = has_new ? list_frames(opt.new_dir, 0) : files;
    const int Q = (int)mfiles.size();
    if (Q == 0) { std::fprintf(stderr, "no images found in %s\n", opt.new_dir.c_str()); return 1; }

    std::vector<uint8_t> frames((size_t)M * N);
    std::vector<uint8_t> new_frames(has_new ? (size_t)Q * N : 0);
    std::vector<uint8_t> masks((size_t)Q * N);
    std::vector<uint32_t> sum((size_t)N, 0);

    // ---- 1. load (parallel over frames; indices >= M are the new frames) ---------
    double t0 = omp_get_wtime();
    int load_errors = 0;
    const int to_load = M + (has_new ? Q : 0);
    #pragma omp parallel for schedule(dynamic) reduction(+:load_errors)
    for (int k = 0; k < to_load; ++k) {
        const bool ok = k < M ? load_frame(files[k], W, H, &frames[(size_t)k * N])
                              : load_frame(mfiles[k - M], W, H, &new_frames[(size_t)(k - M) * N]);
        if (!ok) ++load_errors;
    }
    if (load_errors) return 1;
    const uint8_t* mframes = has_new ? new_frames.data() : frames.data();
    t.load = omp_get_wtime() - t0;

    // ---- 2. background (parallel over pixel slices) -----------------------------
    t0 = omp_get_wtime();
    #pragma omp parallel
    {
        ptrdiff_t lo, hi;
        block_range(N, omp_get_num_threads(), omp_get_thread_num(), lo, hi);
        for (int k = 0; k < M; ++k)
            accumulate(&sum[lo], &frames[(size_t)k * N + lo], hi - lo);
    }
    t.background = omp_get_wtime() - t0;

    // ---- 3. foreground masks (parallel over pixel slices) -----------------------
    t0 = omp_get_wtime();
    long long fg = 0;
    #pragma omp parallel reduction(+:fg)
    {
        ptrdiff_t lo, hi;
        block_range(N, omp_get_num_threads(), omp_get_thread_num(), lo, hi);
        for (int q = 0; q < Q; ++q)
            fg += foreground(&masks[(size_t)q * N + lo], &mframes[(size_t)q * N + lo], &sum[lo],
                             M, opt.threshold, hi - lo);
    }
    t.mask = omp_get_wtime() - t0;

    // ---- 4. save (parallel over frames) -----------------------------------------
    t0 = omp_get_wtime();
    if (opt.save) {
        fs::create_directories(opt.output_dir);
        std::vector<uint8_t> bg8((size_t)N);
        background_u8(bg8.data(), sum.data(), M, N);
        save_gray_png(background_name(opt.output_dir), bg8.data(), W, H);
        const int first = opt.all_masks ? 0 : Q - 1;
        #pragma omp parallel for schedule(dynamic)
        for (int q = first; q < Q; ++q)
            save_gray_png(mask_name(opt.output_dir, mfiles[q]), &masks[(size_t)q * N], W, H);
    }
    t.save = omp_get_wtime() - t0;
    t.total = omp_get_wtime() - t_start;

    report("omp", opt, opt.workers, M, Q, W, H, t, (double)fg / ((double)Q * N));
    return 0;
}
