// bgsub_seq.cpp - Sequential background subtraction (mean filtering).
//
// usage: bgsub_seq <input_dir> <output_dir> [-t TH] [-m MAX_FRAMES] [--new DIR] [--no-save] [--csv FILE]
#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "common.h"

int main(int argc, char** argv) {
    Options opt = parse_args(argc, argv);
    Timings t;
    double t_start = now_sec();

    // ---- input stream: M frames of W x H (they define the background) ----------
    std::vector<std::string> files = list_frames(opt.input_dir, opt.max_frames);
    const int M = (int)files.size();
    if (M == 0) { std::fprintf(stderr, "no images found in %s\n", opt.input_dir.c_str()); return 1; }
    if (M > MAX_FRAMES) { std::fprintf(stderr, "at most %d frames supported\n", MAX_FRAMES); return 1; }
    int W = 0, H = 0;
    if (!image_size(files[0], W, H)) { std::fprintf(stderr, "cannot read %s\n", files[0].c_str()); return 1; }
    const ptrdiff_t N = (ptrdiff_t)W * H;  // pixels per frame

    // ---- frames to segment: the new frames (--new DIR) or the input frames ------
    const bool has_new = !opt.new_dir.empty();
    std::vector<std::string> mfiles = has_new ? list_frames(opt.new_dir, 0) : files;
    const int Q = (int)mfiles.size();
    if (Q == 0) { std::fprintf(stderr, "no images found in %s\n", opt.new_dir.c_str()); return 1; }

    std::vector<uint8_t> frames((size_t)M * N);                    // frame k occupies [k*N, (k+1)*N)
    std::vector<uint8_t> new_frames(has_new ? (size_t)Q * N : 0);
    std::vector<uint8_t> masks((size_t)Q * N);
    std::vector<uint32_t> sum((size_t)N, 0);

    // ---- 1. load ---------------------------------------------------------------
    double t0 = now_sec();
    for (int k = 0; k < M; ++k)
        if (!load_frame(files[k], W, H, &frames[(size_t)k * N])) return 1;
    for (int k = 0; has_new && k < Q; ++k)
        if (!load_frame(mfiles[k], W, H, &new_frames[(size_t)k * N])) return 1;
    const uint8_t* mframes = has_new ? new_frames.data() : frames.data();
    t.load = now_sec() - t0;

    // ---- 2. background: B = (1/M) * sum_k I_k ------------------------------------
    t0 = now_sec();
    for (int k = 0; k < M; ++k) accumulate(sum.data(), &frames[(size_t)k * N], N);
    t.background = now_sec() - t0;

    // ---- 3. foreground masks: X_q = |I_q - B| > TH -------------------------------
    t0 = now_sec();
    long long fg = 0;
    for (int q = 0; q < Q; ++q)
        fg += foreground(&masks[(size_t)q * N], &mframes[(size_t)q * N], sum.data(), M, opt.threshold, N);
    t.mask = now_sec() - t0;

    // ---- 4. save -----------------------------------------------------------------
    t0 = now_sec();
    if (opt.save) {
        fs::create_directories(opt.output_dir);
        std::vector<uint8_t> bg8((size_t)N);
        background_u8(bg8.data(), sum.data(), M, N);
        save_gray_png(background_name(opt.output_dir), bg8.data(), W, H);
        for (int q = opt.all_masks ? 0 : Q - 1; q < Q; ++q)
            save_gray_png(mask_name(opt.output_dir, mfiles[q]), &masks[(size_t)q * N], W, H);
    }
    t.save = now_sec() - t0;
    t.total = now_sec() - t_start;

    report("seq", opt, 1, M, Q, W, H, t, (double)fg / ((double)Q * N));
    return 0;
}
