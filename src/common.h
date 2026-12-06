// common.h - shared helpers for the sequential, OpenMP and MPI versions of
// Background Subtraction by Mean Filtering.
//
//   Background  B(x,y)   = (1/M) * sum_{k=1..M} I_k(x,y)
//   Foreground  X_k(x,y) = 255 if |I_k(x,y) - B(x,y)| > TH else 0
//
// Images are handled as 8-bit grayscale, row-major, width*height bytes.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "../third_party/stb_image.h"
#include "../third_party/stb_image_write.h"

namespace fs = std::filesystem;

// ---------------------------------------------------------------- options
struct Options {
    std::string input_dir;       // folder of input frames (sorted by name) -> background
    std::string new_dir;         // --new: folder of new frames to segment (default: the input frames)
    std::string output_dir;      // where background.png + masks are written
    int threshold = 50;          // TH
    int workers = 1;             // OpenMP threads (ignored by seq / MPI)
    int max_frames = 0;          // 0 = use every frame in the folder
    bool save = true;            // --no-save skips writing output images
    bool all_masks = true;       // --last-mask-only writes only the last mask
    std::string csv;             // append one timing line to this file
};

static void usage(const char* prog) {
    std::fprintf(stderr,
        "usage: %s <input_dir> <output_dir> [options]\n"
        "  The background is the mean of the frames in input_dir. Masks are computed for\n"
        "  the input frames themselves, or for the new frames in DIR when --new DIR is given.\n"
        "      --new DIR         compute the foreground masks of the new frames in DIR\n"
        "  -t, --threshold N     foreground threshold TH (default 50)\n"
        "  -n, --threads N       number of OpenMP threads (omp version only)\n"
        "  -m, --max-frames N    use only the first N frames\n"
        "      --no-save         do not write output images (for benchmarking)\n"
        "      --last-mask-only  write only the last frame's mask\n"
        "      --csv FILE        append a timing line to FILE\n", prog);
}

static Options parse_args(int argc, char** argv) {
    Options o;
    std::vector<std::string> pos;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { usage(argv[0]); std::exit(1); }
            return argv[++i];
        };
        if (a == "-t" || a == "--threshold")       o.threshold = std::atoi(next().c_str());
        else if (a == "-n" || a == "--threads")    o.workers = std::atoi(next().c_str());
        else if (a == "-m" || a == "--max-frames") o.max_frames = std::atoi(next().c_str());
        else if (a == "--no-save")                 o.save = false;
        else if (a == "--last-mask-only")          o.all_masks = false;
        else if (a == "--csv")                     o.csv = next();
        else if (a == "--new")                     o.new_dir = next();
        else if (a == "-h" || a == "--help")       { usage(argv[0]); std::exit(0); }
        else if (!a.empty() && a[0] == '-')        { std::fprintf(stderr, "unknown option %s\n", a.c_str()); usage(argv[0]); std::exit(1); }
        else pos.push_back(a);
    }
    if (pos.size() != 2) { usage(argv[0]); std::exit(1); }
    o.input_dir = pos[0];
    o.output_dir = pos[1];
    if (o.workers < 1) o.workers = 1;
    o.threshold = std::clamp(o.threshold, 0, 255);
    return o;
}

// ---------------------------------------------------------------- timing
static double now_sec() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

// ---------------------------------------------------------------- files
static bool is_image_file(const fs::path& p) {
    std::string e = p.extension().string();
    std::transform(e.begin(), e.end(), e.begin(), [](unsigned char c) { return (char)std::tolower(c); });
    return e == ".png" || e == ".jpg" || e == ".jpeg" || e == ".bmp" || e == ".pgm" || e == ".tga";
}

// Sorted list of the image files in a folder (the input stream, in order).
static std::vector<std::string> list_frames(const std::string& dir, int max_frames) {
    std::vector<std::string> files;
    std::error_code ec;
    for (auto& entry : fs::directory_iterator(dir, ec))
        if (entry.is_regular_file() && is_image_file(entry.path()))
            files.push_back(entry.path().string());
    std::sort(files.begin(), files.end());
    if (max_frames > 0 && (int)files.size() > max_frames) files.resize(max_frames);
    return files;
}

// Loads a frame straight into `dst` (W*H bytes); reports an error if it cannot be read
// or its size differs from the first frame.
static bool load_frame(const std::string& path, int W, int H, uint8_t* dst) {
    int w = 0, h = 0, c = 0;
    unsigned char* data = stbi_load(path.c_str(), &w, &h, &c, 1);
    if (!data || w != W || h != H) {
        std::fprintf(stderr, "cannot load %s (or its size differs from %dx%d)\n", path.c_str(), W, H);
        if (data) stbi_image_free(data);
        return false;
    }
    std::memcpy(dst, data, (size_t)W * H);
    stbi_image_free(data);
    return true;
}

// |I*M - sum| must fit in an int: 255 * M < 2^31.
static const int MAX_FRAMES = 8000000;

// Reads only the image size (cheap).
static bool image_size(const std::string& path, int& w, int& h) {
    int c = 0;
    return stbi_info(path.c_str(), &w, &h, &c) != 0;
}

static bool save_gray_png(const std::string& path, const uint8_t* px, int w, int h) {
    return stbi_write_png(path.c_str(), w, h, 1, px, w) != 0;
}

static std::string mask_name(const std::string& out_dir, const std::string& frame_path) {
    return (fs::path(out_dir) / ("mask_" + fs::path(frame_path).stem().string() + ".png")).string();
}

static std::string background_name(const std::string& out_dir) {
    return (fs::path(out_dir) / "background.png").string();
}

// ---------------------------------------------------------------- kernels
// The per-pixel work, shared by all three versions so they run identical (auto-vectorized) code.
// Each version only decides WHICH range of pixels / frames a worker processes.

// sum[i] += frame[i] for i in [0, n)
static void accumulate(uint32_t* __restrict sum, const uint8_t* __restrict frame, ptrdiff_t n) {
    for (ptrdiff_t i = 0; i < n; ++i) sum[i] += frame[i];
}

// Foreground test |I - B| > TH with B = sum / M, done exactly in integers:
//   |I - sum/M| > TH   <=>   |I*M - sum| > TH*M
// Writes 255 / 0 to mask[i] and returns the number of foreground pixels in [0, n).
static long long foreground(uint8_t* __restrict mask, const uint8_t* __restrict frame,
                            const uint32_t* __restrict sum, int M, int TH, ptrdiff_t n) {
    const int thM = TH * M;
    int count = 0;  // per call (n <= frame size), widened by caller
    // Written branch-free (no if / ?:) so the compiler can vectorize it (SIMD).
    for (ptrdiff_t i = 0; i < n; ++i) {
        const int d = (int)frame[i] * M - (int)sum[i];
        const int s = d >> 31;                  // 0 if d >= 0, -1 if d < 0
        const int ad = (d ^ s) - s;             // |d|
        const int on = (int)((unsigned)(thM - ad) >> 31);  // 1 if |d| > thM else 0
        mask[i] = (uint8_t)(on * 255);
        count += on;
    }
    return count;
}

// Background image for display: round(sum / M).
static void background_u8(uint8_t* out, const uint32_t* sum, int M, ptrdiff_t n) {
    for (ptrdiff_t i = 0; i < n; ++i) out[i] = (uint8_t)((sum[i] + (uint32_t)M / 2) / (uint32_t)M);
}

// Splits [0, n) into `parts` nearly equal contiguous blocks; returns block `p` as [lo, hi).
static void block_range(ptrdiff_t n, int parts, int p, ptrdiff_t& lo, ptrdiff_t& hi) {
    const ptrdiff_t base = n / parts, extra = n % parts;
    lo = p * base + std::min<ptrdiff_t>(p, extra);
    hi = lo + base + (p < extra ? 1 : 0);
}

// ---------------------------------------------------------------- report
struct Timings {
    double load = 0, background = 0, mask = 0, save = 0, total = 0;
    double compute() const { return background + mask; }
};

// Prints a human-readable summary and optionally appends a CSV row:
// version,workers,frames,width,height,threshold,load,background,mask,compute,save,total,fg_ratio
// `frames` = M frames averaged into the background, `mask_frames` = frames that got a mask.
static void report(const char* version, const Options& o, int workers, int frames, int mask_frames,
                   int w, int h, const Timings& t, double fg_ratio) {
    std::printf("[%s] workers=%d frames=%d size=%dx%d TH=%d\n", version, workers, frames, w, h, o.threshold);
    if (!o.new_dir.empty())
        std::printf("  masks for %d new frame(s) from %s\n", mask_frames, o.new_dir.c_str());
    std::printf("  load       %9.4f s\n", t.load);
    std::printf("  background %9.4f s\n", t.background);
    std::printf("  mask       %9.4f s\n", t.mask);
    std::printf("  compute    %9.4f s   (background + mask)\n", t.compute());
    std::printf("  save       %9.4f s\n", t.save);
    std::printf("  total      %9.4f s\n", t.total);
    std::printf("  foreground pixels: %.2f%%\n", 100.0 * fg_ratio);
    if (!o.csv.empty()) {
        bool fresh = !fs::exists(o.csv);
        if (FILE* f = std::fopen(o.csv.c_str(), "a")) {
            if (fresh) std::fprintf(f, "version,workers,frames,width,height,threshold,load,background,mask,compute,save,total,fg_ratio\n");
            std::fprintf(f, "%s,%d,%d,%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n", version, workers, frames, w, h,
                         o.threshold, t.load, t.background, t.mask, t.compute(), t.save, t.total, fg_ratio);
            std::fclose(f);
        }
    }
}
