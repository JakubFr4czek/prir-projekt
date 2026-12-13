#pragma once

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

__device__ inline int pixel_x() { return int(blockIdx.x * blockDim.x + threadIdx.x); }
__device__ inline int pixel_y() { return int(blockIdx.y * blockDim.y + threadIdx.y); }

__global__ void gauss_h(const uint8_t* I, uint16_t* A, int W, int H, Taps t) {
    const int x = pixel_x(), y = pixel_y();
    if (x >= W || y >= H) return;  // the last blocks may stick out of the image
    uint32_t sum = 0;
    for (int i = -t.r; i <= t.r; ++i)
        sum += t.q[i + t.r] * I[y * W + reflect101(x + i, W)];
    A[y * W + x] = uint16_t(sum);
}

__global__ void gauss_v(const uint16_t* A, uint8_t* B, int W, int H, Taps t) {
    const int x = pixel_x(), y = pixel_y();
    if (x >= W || y >= H) return;
    uint32_t sum = 0;
    for (int j = -t.r; j <= t.r; ++j)
        sum += t.q[j + t.r] * A[reflect101(y + j, H) * W + x];
    B[y * W + x] = uint8_t((sum + 32768u) >> 16);
}

__global__ void sobel(const uint8_t* B, uint32_t* D, int W, int H) {
    const int x = pixel_x(), y = pixel_y();
    if (x >= W || y >= H) return;
    D[y * W + x] = sobel_d([&](int dx, int dy) -> int {
        return B[reflect101(y + dy, H) * W + reflect101(x + dx, W)];
    });
}

__global__ void threshold(const uint32_t* D, uint8_t* M, int W, int H, uint32_t T2) {
    const int x = pixel_x(), y = pixel_y();
    if (x >= W || y >= H) return;
    M[y * W + x] = D[y * W + x] > T2 ? 255 : 0;
}

// Fused variants. They run the same operations in fewer kernels, so that intermediate images are
// not written to GPU memory and read back; the rounding of B stays where it is.

// F1: the thread that computes the edge strength compares it with the threshold at once, so the
// image D is never stored.
__global__ void sobel_threshold(const uint8_t* B, uint8_t* M, int W, int H, uint32_t T2) {
    const int x = pixel_x(), y = pixel_y();
    if (x >= W || y >= H) return;
    const uint32_t d = sobel_d([&](int dx, int dy) -> int {
        return B[reflect101(y + dy, H) * W + reflect101(x + dx, W)];
    });
    M[y * W + x] = d > T2 ? 255 : 0;
}

// F2 and F3 split the image into tiles of TW×TH pixels. A block of (TW+2)×(TH+2) threads, one per
// pixel of B in the tile plus a 1-pixel margin for Sobel, keeps its intermediate images in shared
// memory, which is fast and private to the block. The vertical blur needs r more rows of A above
// and below, so the window of A has TH + 2r + 2 rows. Every pixel of a window is read through
// reflect101, also where the margin lies outside the image; blurring such reflected data gives
// exactly the reflected blurred pixel, because both reflect101 and the weights are symmetric.
template <int TW, int TH, int Capacity = kMaxRadius>
using TileA = uint16_t[TH + 2 * Capacity + 2][TW + 2];
template <int TW, int TH>
using TileB = uint8_t[TH + 2][TW + 2];

// Last part of F2 and F3: vertical blur of the A window into B, then Sobel and threshold for the
// pixels of the tile. Every thread of the block must call it, because it contains a barrier.
template <int TW, int TH, int Capacity = kMaxRadius>
__device__ __forceinline__ void blur_v_sobel_tile(const TileA<TW, TH, Capacity>& sA, TileB<TW, TH>& sB,
                                                  uint8_t* M, int W, int H, const Taps& t, int r,
                                                  uint32_t T2) {
    const int tx = int(threadIdx.x), ty = int(threadIdx.y);
    uint32_t sum = 0;
    for (int j = -r; j <= r; ++j)
        sum += t.q[j + r] * sA[ty + r + j][tx];
    sB[ty][tx] = uint8_t((sum + 32768u) >> 16);
    __syncthreads();

    // Only now may threads leave: before the barrier every one of them has to take part.
    const int x = int(blockIdx.x) * TW - 1 + tx, y = int(blockIdx.y) * TH - 1 + ty;
    if (tx == 0 || tx == TW + 1 || ty == 0 || ty == TH + 1 || x >= W || y >= H) return;
    const uint32_t d = sobel_d([&](int dx, int dy) -> int { return sB[ty + dy][tx + dx]; });
    M[y * W + x] = d > T2 ? 255 : 0;
}

// F2: vertical blur, Sobel and threshold in one kernel; A still comes from gauss_h in GPU memory.
// The tile position comes from blockIdx * TW, not blockDim, because the block is larger than the
// tile.
template <int TW, int TH>
__global__ void fused_v_sobel(const uint16_t* A, uint8_t* M, int W, int H, Taps t, uint32_t T2) {
    __shared__ TileA<TW, TH> sA;
    __shared__ TileB<TW, TH> sB;
    const int tx = int(threadIdx.x), ty = int(threadIdx.y);
    const int x0 = int(blockIdx.x) * TW, y0 = int(blockIdx.y) * TH;

    // The window of A is taller than the block, so each thread loads every (TH+2)-th row.
    const int AH = TH + 2 * t.r + 2;
    for (int wy = ty; wy < AH; wy += TH + 2)
        sA[wy][tx] = A[reflect101(y0 - 1 - t.r + wy, H) * W + reflect101(x0 - 1 + tx, W)];
    __syncthreads();

    blur_v_sobel_tile<TW, TH>(sA, sB, M, W, H, t, t.r, T2);
}

// F3: the whole pipeline in one kernel. The tile loads the input with a margin of r + 1, blurs it
// horizontally into the local A window and continues as F2.
// The default instantiation sizes its buffers for any supported runtime radius.
template <int TW, int TH, int FixedRadius = -1>
__global__ void fused_all(const uint8_t* I, uint8_t* M, int W, int H, Taps t, uint32_t T2) {
    constexpr int capacity = FixedRadius < 0 ? kMaxRadius : FixedRadius;
    const int r = FixedRadius < 0 ? t.r : FixedRadius;
    __shared__ uint8_t sI[TH + 2 * capacity + 2][TW + 2 * capacity + 2];
    __shared__ TileA<TW, TH, capacity> sA;
    __shared__ TileB<TW, TH> sB;
    const int tx = int(threadIdx.x), ty = int(threadIdx.y);
    const int x0 = int(blockIdx.x) * TW, y0 = int(blockIdx.y) * TH;

    const int IW = TW + 2 * r + 2, IH = TH + 2 * r + 2;
    for (int wy = ty; wy < IH; wy += TH + 2)
        for (int wx = tx; wx < IW; wx += TW + 2)
            sI[wy][wx] = I[reflect101(y0 - 1 - r + wy, H) * W + reflect101(x0 - 1 - r + wx, W)];
    __syncthreads();

    // Horizontal blur of every row of the window, for the columns of the tile and its margin.
    for (int ay = ty; ay < IH; ay += TH + 2) {
        uint32_t sum = 0;
        for (int i = -r; i <= r; ++i)
            sum += t.q[i + r] * sI[ay][tx + r + i];
        sA[ay][tx] = uint16_t(sum);
    }
    __syncthreads();

    blur_v_sobel_tile<TW, TH, capacity>(sA, sB, M, W, H, t, r, T2);
}
