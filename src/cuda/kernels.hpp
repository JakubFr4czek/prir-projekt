#pragma once

#include <cassert>
#include <cstdint>

#include "pipeline/pipeline.hpp"

// Variants R and S run one kernel per stage, in which every thread computes one pixel; the fused
// kernels further below are described where they are defined. GPU buffers are tightly packed, so
// pixel (x, y) is at y * W + x. The blur loops repeat those of the reference engine with the same types
// and rounding, and reflect101 and sobel_d are the very functions the CPU engines call.

// The weights are passed to a kernel by value, which is simpler than copying them to the GPU.
struct Taps {
    int r;
    uint32_t q[2 * kMaxRadius + 1];
};

// ceil(3 * sigma) for the default sigma = 1. F2 and F3 have kernels compiled for this radius, whose
// shared-memory windows are sized for it instead of kMaxRadius.
inline constexpr int kSpecializedRadius = 3;

__device__ inline int pixel_x() {
    return int(blockIdx.x * blockDim.x + threadIdx.x);
}
__device__ inline int pixel_y() {
    return int(blockIdx.y * blockDim.y + threadIdx.y);
}

__global__ void gauss_h(const uint8_t* input, uint16_t* horizontal_blur, int width, int height,
                        Taps t) {
    const int x = pixel_x(), y = pixel_y();
    if (x >= width || y >= height)
        return; // the last blocks may stick out of the image
    uint32_t sum = 0;
    for (int i = -t.r; i <= t.r; ++i)
        sum += t.q[i + t.r] * input[y * width + reflect101(x + i, width)];
    horizontal_blur[y * width + x] = uint16_t(sum);
}

__global__ void gauss_v(const uint16_t* horizontal_blur, uint8_t* blurred, int width, int height,
                        Taps t) {
    const int x = pixel_x(), y = pixel_y();
    if (x >= width || y >= height)
        return;
    uint32_t sum = 0;
    for (int j = -t.r; j <= t.r; ++j)
        sum += t.q[j + t.r] * horizontal_blur[reflect101(y + j, height) * width + x];
    blurred[y * width + x] = uint8_t((sum + 32768u) >> 16);
}

__global__ void sobel(const uint8_t* blurred, uint32_t* strength_squared, int width, int height) {
    const int x = pixel_x(), y = pixel_y();
    if (x >= width || y >= height)
        return;
    strength_squared[y * width + x] = sobel_d([&](int dx, int dy) -> int {
        return blurred[reflect101(y + dy, height) * width + reflect101(x + dx, width)];
    });
}

__global__ void threshold(const uint32_t* strength_squared, uint8_t* mask, int width, int height,
                          uint32_t threshold_squared) {
    const int x = pixel_x(), y = pixel_y();
    if (x >= width || y >= height)
        return;
    mask[y * width + x] = strength_squared[y * width + x] > threshold_squared ? 255 : 0;
}

// Fused variants. They run the same operations in fewer kernels, so that intermediate images are
// not written to GPU memory and read back; the rounding of B stays where it is.

// F1: the thread that computes the edge strength compares it with the threshold at once, so the
// image D is never stored.
__global__ void sobel_threshold(const uint8_t* blurred, uint8_t* mask, int width, int height,
                                uint32_t threshold_squared) {
    const int x = pixel_x(), y = pixel_y();
    if (x >= width || y >= height)
        return;
    const uint32_t d = sobel_d([&](int dx, int dy) -> int {
        return blurred[reflect101(y + dy, height) * width + reflect101(x + dx, width)];
    });
    mask[y * width + x] = d > threshold_squared ? 255 : 0;
}

// F2 and F3 split the image into tiles of TW×TH pixels. A block of (TW+2)×(TH+2) threads, one per
// pixel of B in the tile plus a 1-pixel margin for Sobel, keeps its intermediate images in shared
// memory, which is fast and private to the block. The vertical blur needs r more rows of A above
// and below, so the window of A has TH + 2r + 2 rows. Every pixel of a window is read through
// reflect101, also where the margin lies outside the image; blurring such reflected data gives
// exactly the reflected blurred pixel, because both reflect101 and the weights are symmetric.
template <int TileWidth, int TileHeight, int Capacity = kMaxRadius>
using HorizontalBlurTile = uint16_t[TileHeight + 2 * Capacity + 2][TileWidth + 2];
template <int TileWidth, int TileHeight> using BlurredTile = uint8_t[TileHeight + 2][TileWidth + 2];

// Last part of F2 and F3: vertical blur of the A window into B, then Sobel and threshold for the
// pixels of the tile. Every thread of the block must call it, because it contains a barrier.
template <int TileWidth, int TileHeight, int Capacity = kMaxRadius>
__device__ __forceinline__ void
blur_v_sobel_tile(const HorizontalBlurTile<TileWidth, TileHeight, Capacity>& shared_horizontal_blur,
                  BlurredTile<TileWidth, TileHeight>& shared_blurred, uint8_t* mask, int width,
                  int height, const Taps& t, int r, uint32_t threshold_squared) {
    const int tx = int(threadIdx.x), ty = int(threadIdx.y);
    uint32_t sum = 0;
#pragma unroll
    for (int j = -r; j <= r; ++j)
        sum += t.q[j + r] * shared_horizontal_blur[ty + r + j][tx];
    shared_blurred[ty][tx] = uint8_t((sum + 32768u) >> 16);
    __syncthreads();

    // Only now may threads leave: before the barrier every one of them has to take part.
    const int x = int(blockIdx.x) * TileWidth - 1 + tx, y = int(blockIdx.y) * TileHeight - 1 + ty;
    if (tx == 0 || tx == TileWidth + 1 || ty == 0 || ty == TileHeight + 1 || x >= width ||
        y >= height)
        return;
    const uint32_t d =
        sobel_d([&](int dx, int dy) -> int { return shared_blurred[ty + dy][tx + dx]; });
    mask[y * width + x] = d > threshold_squared ? 255 : 0;
}

// F2: vertical blur, Sobel and threshold in one kernel; A still comes from gauss_h in GPU memory.
// The tile position comes from blockIdx * TileWidth, not blockDim, because the block is larger than
// the tile. As in F3, the default instantiation sizes its window for any supported runtime radius
// and FixedRadius >= 0 compiles a kernel for that radius only.
template <int TileWidth, int TileHeight, int FixedRadius = -1>
__global__ void fused_v_sobel(const uint16_t* horizontal_blur, uint8_t* mask, int width, int height,
                              Taps t, uint32_t threshold_squared) {
    constexpr int capacity = FixedRadius < 0 ? kMaxRadius : FixedRadius;
    assert(FixedRadius < 0 || t.r == FixedRadius);
    const int r = FixedRadius < 0 ? t.r : FixedRadius;
    __shared__ HorizontalBlurTile<TileWidth, TileHeight, capacity> shared_horizontal_blur;
    __shared__ BlurredTile<TileWidth, TileHeight> shared_blurred;
    const int tx = int(threadIdx.x), ty = int(threadIdx.y);
    const int x0 = int(blockIdx.x) * TileWidth, y0 = int(blockIdx.y) * TileHeight;

    // The window of A is taller than the block, so each thread loads every (TH+2)-th row.
    const int window_height = TileHeight + 2 * r + 2;
    for (int wy = ty; wy < window_height; wy += TileHeight + 2)
        shared_horizontal_blur[wy][tx] =
            horizontal_blur[reflect101(y0 - 1 - r + wy, height) * width +
                            reflect101(x0 - 1 + tx, width)];
    __syncthreads();

    blur_v_sobel_tile<TileWidth, TileHeight, capacity>(shared_horizontal_blur, shared_blurred, mask,
                                                       width, height, t, r, threshold_squared);
}

// F3: the whole pipeline in one kernel. The tile loads the input with a margin of r + 1, blurs it
// horizontally into the local A window and continues as F2.
// The default instantiation sizes its buffers for any supported runtime radius.
template <int TileWidth, int TileHeight, int FixedRadius = -1>
__global__ void fused_all(const uint8_t* input, uint8_t* mask, int width, int height, Taps t,
                          uint32_t threshold_squared) {
    constexpr int capacity = FixedRadius < 0 ? kMaxRadius : FixedRadius;
    // The weights in t must belong to the compiled radius, which enqueue_fused checks.
    assert(FixedRadius < 0 || t.r == FixedRadius);
    const int r = FixedRadius < 0 ? t.r : FixedRadius;
    __shared__ uint8_t shared_input[TileHeight + 2 * capacity + 2][TileWidth + 2 * capacity + 2];
    __shared__ HorizontalBlurTile<TileWidth, TileHeight, capacity> shared_horizontal_blur;
    __shared__ BlurredTile<TileWidth, TileHeight> shared_blurred;
    const int tx = int(threadIdx.x), ty = int(threadIdx.y);
    const int x0 = int(blockIdx.x) * TileWidth, y0 = int(blockIdx.y) * TileHeight;

    const int input_width = TileWidth + 2 * r + 2, input_height = TileHeight + 2 * r + 2;
    for (int wy = ty; wy < input_height; wy += TileHeight + 2)
        for (int wx = tx; wx < input_width; wx += TileWidth + 2)
            shared_input[wy][wx] = input[reflect101(y0 - 1 - r + wy, height) * width +
                                         reflect101(x0 - 1 - r + wx, width)];
    __syncthreads();

    // Horizontal blur of every row of the window, for the columns of the tile and its margin.
    for (int ay = ty; ay < input_height; ay += TileHeight + 2) {
        uint32_t sum = 0;
#pragma unroll
        for (int i = -r; i <= r; ++i)
            sum += t.q[i + r] * shared_input[ay][tx + r + i];
        shared_horizontal_blur[ay][tx] = uint16_t(sum);
    }
    __syncthreads();

    blur_v_sobel_tile<TileWidth, TileHeight, capacity>(shared_horizontal_blur, shared_blurred, mask,
                                                       width, height, t, r, threshold_squared);
}
