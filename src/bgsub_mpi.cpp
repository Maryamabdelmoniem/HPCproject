// bgsub_mpi.cpp - MPI (distributed memory) background subtraction (mean filtering).
//
// usage: mpiexec -n P bgsub_mpi <input_dir> <output_dir> [-t TH] [-m MAX_FRAMES] [--new DIR] [--no-save] [--csv FILE]
//
// Parallel strategy (frame / temporal decomposition)
//   * The M frames are split into P contiguous blocks (sizes differ by at most 1). Each rank loads
//     ONLY its own frames from disk, so no raw image data is ever sent between processes.
//   * Each rank computes a partial per-pixel sum of its frames.
//   * MPI_Allreduce(SUM) combines the partial sums: every rank now holds the global sum, i.e. the
//     background B = sum / M. This is the only large message: W*H 32-bit integers.
//   * Each rank computes the foreground masks of its own frames (needs only B and its own frames)
//     and writes them to disk itself. Rank 0 also writes background.png.
//     With --new DIR the new frames are split across the ranks the same way and each rank
//     segments its share against the shared background (only B is needed, no extra messages).
//   * MPI_Reduce collects the foreground-pixel count for the summary.
// The number of processes is whatever mpiexec -n gives; P > M is allowed (extra ranks get no frames).
#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "common.h"

#include <mpi.h>

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, P = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    Options opt = parse_args(argc, argv);
    Timings t;
    MPI_Barrier(MPI_COMM_WORLD);
    double t_start = MPI_Wtime();

    // ---- 0. rank 0 inspects the input and broadcasts M, W, H -------------------
    // Every rank lists the folder itself (same sorted order), so file names are not sent.
    std::vector<std::string> files = list_frames(opt.input_dir, opt.max_frames);
    int meta[3] = {0, 0, 0};  // M, W, H
    if (rank == 0) {
        meta[0] = (int)files.size();
        if (meta[0] > 0 && !image_size(files[0], meta[1], meta[2])) meta[0] = -1;
    }
    MPI_Bcast(meta, 3, MPI_INT, 0, MPI_COMM_WORLD);
    const int M = meta[0], W = meta[1], H = meta[2];
    if (M <= 0 || M > MAX_FRAMES || (int)files.size() != M) {
        if (rank == 0) std::fprintf(stderr, "no readable images (or too many) in %s\n", opt.input_dir.c_str());
        MPI_Finalize();
        return 1;
    }
    const ptrdiff_t N = (ptrdiff_t)W * H;

    // block distribution of frames: rank r gets [first, first + count)
    ptrdiff_t lo, hi;
    block_range(M, P, rank, lo, hi);
    const int first = (int)lo, count = (int)(hi - lo);

    // frames to segment: the new frames (--new DIR), split across the ranks the same way,
    // or (default) each rank's own input frames.
    const bool has_new = !opt.new_dir.empty();
    std::vector<std::string> mfiles = has_new ? list_frames(opt.new_dir, 0) : files;
    int Q = (int)mfiles.size();
    MPI_Bcast(&Q, 1, MPI_INT, 0, MPI_COMM_WORLD);  // every rank must agree on the frame list
    if (Q <= 0 || (int)mfiles.size() != Q) {
        if (rank == 0) std::fprintf(stderr, "no readable images in %s\n", opt.new_dir.c_str());
        MPI_Finalize();
        return 1;
    }
    block_range(Q, P, rank, lo, hi);
    const int mfirst = has_new ? (int)lo : first;
    const int mcount = has_new ? (int)(hi - lo) : count;

    std::vector<uint8_t> frames((size_t)count * N);
    std::vector<uint8_t> new_frames(has_new ? (size_t)mcount * N : 0);
    std::vector<uint8_t> masks((size_t)mcount * N);
    std::vector<uint32_t> local_sum((size_t)N, 0), sum((size_t)N, 0);
    MPI_Barrier(MPI_COMM_WORLD);

    // ---- 1. each rank loads only its own frames --------------------------------
    double t0 = MPI_Wtime();
    int bad = 0;
    for (int k = 0; k < count; ++k)
        if (!load_frame(files[first + k], W, H, &frames[(size_t)k * N])) ++bad;
    for (int k = 0; has_new && k < mcount; ++k)
        if (!load_frame(mfiles[mfirst + k], W, H, &new_frames[(size_t)k * N])) ++bad;
    const uint8_t* mframes = has_new ? new_frames.data() : frames.data();
    int bad_total = 0;
    MPI_Allreduce(&bad, &bad_total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);  // also ends the phase
    if (bad_total) { MPI_Finalize(); return 1; }
    t.load = MPI_Wtime() - t0;

    // ---- 2. background: local partial sums + global Allreduce --------------------
    //         B = sum / M is never stored as float: the mask test uses sum directly.
    t0 = MPI_Wtime();
    for (int k = 0; k < count; ++k) accumulate(local_sum.data(), &frames[(size_t)k * N], N);
    // MPI counts are int: send in chunks so very large images (> 2^30 pixels) still work.
    const ptrdiff_t CHUNK = (ptrdiff_t)1 << 30;
    for (ptrdiff_t off = 0; off < N; off += CHUNK) {
        int n = (int)std::min(CHUNK, N - off);
        MPI_Allreduce(&local_sum[off], &sum[off], n, MPI_UNSIGNED, MPI_SUM, MPI_COMM_WORLD);
    }
    MPI_Barrier(MPI_COMM_WORLD);
    t.background = MPI_Wtime() - t0;

    // ---- 3. foreground masks of the local frames --------------------------------
    t0 = MPI_Wtime();
    long long fg_local = 0, fg = 0;
    for (int q = 0; q < mcount; ++q)
        fg_local += foreground(&masks[(size_t)q * N], &mframes[(size_t)q * N], sum.data(), M, opt.threshold, N);
    MPI_Reduce(&fg_local, &fg, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Barrier(MPI_COMM_WORLD);
    t.mask = MPI_Wtime() - t0;

    // ---- 4. every rank writes its own masks --------------------------------------
    t0 = MPI_Wtime();
    if (opt.save) {
        if (rank == 0) {
            fs::create_directories(opt.output_dir);
            std::vector<uint8_t> bg8((size_t)N);
            background_u8(bg8.data(), sum.data(), M, N);
            save_gray_png(background_name(opt.output_dir), bg8.data(), W, H);
        }
        MPI_Barrier(MPI_COMM_WORLD);  // output folder exists before the others write
        for (int q = 0; q < mcount; ++q) {
            const int g = mfirst + q;  // global index in the list of frames to segment
            if (opt.all_masks || g == Q - 1)
                save_gray_png(mask_name(opt.output_dir, mfiles[g]), &masks[(size_t)q * N], W, H);
        }
    }
    MPI_Barrier(MPI_COMM_WORLD);
    t.save = MPI_Wtime() - t0;
    t.total = MPI_Wtime() - t_start;

    if (rank == 0) report("mpi", opt, P, M, Q, W, H, t, (double)fg / ((double)Q * N));
    MPI_Finalize();
    return 0;
}
