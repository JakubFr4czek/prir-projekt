#pragma once

#include <cstdint>

#include "pipeline/border.hpp"
#include "pipeline/image.hpp"
#include "pipeline/params.hpp"

using GrayIn = ImageView<const uint8_t>;
using GrayOut = ImageView<uint8_t>;

// The Gaussian blur is separable, so it runs as two 1D passes, first horizontal, then vertical.
// Each function computes one row y, which lets the OpenMP engine split rows between threads.
//
// The horizontal pass accumulates q[i] * input(x + i, y) without dividing, up to
// 255 * 256 = 65,280. Keep this sum in uint16_t until the vertical pass.
void gauss_h_row(const Params& p, GrayIn input, ImageView<uint16_t> horizontal_blur, int y);

// The vertical pass sums q[j] * horizontal_blur(x, y + j) and stores (sum + 32768) >> 16,
// which divides by 65,536 = 256² and rounds halves up. This is the only rounding of the blur.
void gauss_v_row(const Params& p, ImageView<const uint16_t> horizontal_blur, GrayOut blurred,
                 int y);

struct Gradient {
    int gx;
    int gy;
};

// The Sobel filter measures how sharply brightness changes around a pixel of the blurred image B.
// gx > 0 means it is brighter to the right, gy > 0 that it is brighter below; both lie in ±1020.
// `a(dx, dy)` returns the pixel at offset (dx, dy), each in -1..1, as an int. The caller applies
// the border rule, so the same code runs on the CPU and the GPU.
template <class Sample> PIPELINE_FN inline Gradient sobel_gradient(Sample a) {
    const int gx = -a(-1, -1) + a(1, -1) - 2 * a(-1, 0) + 2 * a(1, 0) - a(-1, 1) + a(1, 1);
    const int gy = -a(-1, -1) - 2 * a(0, -1) - a(1, -1) + a(-1, 1) + 2 * a(0, 1) + a(1, 1);
    return {gx, gy};
}

// Only the strength of the change matters for edges, so the result is D = gx² + gy², at most
// 2 * 1020² = 2,080,800.
template <class Sample> PIPELINE_FN inline uint32_t sobel_d(Sample a) {
    const Gradient g = sobel_gradient(a);
    return static_cast<uint32_t>(g.gx * g.gx + g.gy * g.gy);
}

// Reads the blurred image B and writes row y of the mask M: 255 for an edge, 0 for background.
// A pixel is an edge when the gradient length exceeds the threshold T, which is checked as D > T²
// to avoid the square root. threshold_squared comes from the caller; T up to 65,535 keeps it within uint32_t.
void sobel_threshold_row(uint32_t threshold_squared, GrayIn blurred, GrayOut mask, int y);

// Diagnostic version of the row above: writes gx and gy of row y instead of the mask, so that two
// engines can be compared stage by stage. Both fit in int16_t.
void sobel_gradient_row(GrayIn blurred, ImageView<int16_t> gradient_x,
                        ImageView<int16_t> gradient_y, int y);

// Buffers between the stages, allocated once per resolution, outside the measured part.
struct Workspace {
    Image<uint16_t> horizontal_blur;
    Image<uint8_t> blurred;
    Workspace(int w, int h) : horizontal_blur(w, h), blurred(w, h) {}
};

// Reference engine: blur, Sobel and threshold of one frame, row by row. Other engines must
// produce the same mask byte for byte. ws.blurred holds the blurred frame afterwards.
void process_frame_seq(const Params& p, GrayIn in, GrayOut mask, Workspace& ws);

// Draws the edges on the color frame: pixels whose mask is 255 are blended with the edge color,
// the rest of the frame stays unchanged.
void apply_overlay(RgbImage& frame, ImageView<const uint8_t> mask);

// Every engine has this signature, so the program and the tests can pick one at run time.
using EngineFn = void (*)(const Params&, GrayIn, GrayOut, Workspace&);

// The OpenMP engine splits the rows of each stage between threads. It exists only in builds with
// PIPELINE_WITH_OPENMP=ON, which define PIPELINE_HAVE_OPENMP.
void process_frame_omp(const Params& p, GrayIn in, GrayOut mask, Workspace& ws);

// Half-open range [begin, end) of frame indices.
struct FrameRange {
    int64_t begin;
    int64_t end;
};

// Frames of process `rank` out of `size` when n independent frames are split statically: rank r
// takes [r*n/size, (r+1)*n/size), which gives every frame to exactly one process, also for n < size.
inline FrameRange frame_range(int rank, int size, int64_t n) {
    return {rank * n / size, (rank + 1) * n / size};
}
