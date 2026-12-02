#pragma once

#include <cstdint>

#include "pipeline/pipeline.hpp"

// One kernel per stage; every thread computes one pixel. GPU buffers are tightly packed, so pixel
// (x, y) is at y * W + x. The blur loops repeat those of the reference engine with the same types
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
