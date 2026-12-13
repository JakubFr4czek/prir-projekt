#pragma once

// Host side of the GPU engine, shared by the program and the tests.

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#include "kernels.hpp"
#include "pipeline/engine_cuda.hpp"
#include "pipeline/measure.hpp"

// CUDA reports errors as return codes. This turns a failure into an exception, which ends the
// program with CUDA's description of the error.
inline void check(cudaError_t result) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(result));
}

inline int ceil_div(int a, int b) {
    return (a + b - 1) / b;
}

// Everything a frame needs besides its pixels.
struct Job {
    int width, height;
    Taps taps;
    uint32_t threshold_squared;
    Variant variant;
    TileSize tile; // used by F2 and F3 only
};

inline Job make_job(const Params& p, int width, int height, Variant v, TileSize tile = kTiles[0]) {
    Job job{width, height, {}, p.threshold * p.threshold, v, tile};
    job.taps.r = p.radius;
    std::memcpy(job.taps.q, p.q.data(), sizeof(job.taps.q));
    return job;
}

// Resources of one frame in flight: GPU buffers, host memory and the stream its work goes to.
// Host memory is pinned (page-locked), which lets the GPU copy it without an extra staging copy.
struct Slot {
    uint8_t* host_input = nullptr;
    uint8_t* host_mask = nullptr;
    uint8_t* device_input = nullptr;
    uint16_t* device_horizontal_blur = nullptr;
    uint8_t* device_blurred = nullptr;
    uint32_t* device_strength_squared = nullptr;
    uint8_t* device_mask = nullptr;
    uint16_t* host_horizontal_blur = nullptr; // used only by variant R
    uint8_t* host_blurred = nullptr;
    uint32_t* host_strength_squared = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t done = nullptr;
    cudaEvent_t kernels_begin =
        nullptr; // around the kernels (in R also its copies), for the time C_i
    cudaEvent_t kernels_end = nullptr;
    int frame = -1;           // number of the frame in flight, -1 when the slot is free
    bool downloading = false; // the download of that frame and `done` are queued
};

// All variants get the same allocations and kind of host memory, so that only the place of the
// data differs between them. `n` is the number of pixels of the largest frame.
inline void create_slot(Slot& s, std::size_t n) {
    check(cudaHostAlloc(reinterpret_cast<void**>(&s.host_input), n, cudaHostAllocDefault));
    check(cudaHostAlloc(reinterpret_cast<void**>(&s.host_mask), n, cudaHostAllocDefault));
    check(cudaHostAlloc(reinterpret_cast<void**>(&s.host_horizontal_blur), 2 * n,
                        cudaHostAllocDefault));
    check(cudaHostAlloc(reinterpret_cast<void**>(&s.host_blurred), n, cudaHostAllocDefault));
    check(cudaHostAlloc(reinterpret_cast<void**>(&s.host_strength_squared), 4 * n,
                        cudaHostAllocDefault));
    check(cudaMalloc(reinterpret_cast<void**>(&s.device_input), n));
    check(cudaMalloc(reinterpret_cast<void**>(&s.device_horizontal_blur), 2 * n));
    check(cudaMalloc(reinterpret_cast<void**>(&s.device_blurred), n));
    check(cudaMalloc(reinterpret_cast<void**>(&s.device_strength_squared), 4 * n));
    check(cudaMalloc(reinterpret_cast<void**>(&s.device_mask), n));
    check(cudaStreamCreate(&s.stream));
    check(cudaEventCreate(&s.done));
    check(cudaEventCreate(&s.kernels_begin));
    check(cudaEventCreate(&s.kernels_end));
}

// Releases what create_slot allocated; errors are ignored, because this also runs on error paths.
inline void free_slot(Slot& s) {
    for (void* p : {static_cast<void*>(s.host_input), static_cast<void*>(s.host_mask),
                    static_cast<void*>(s.host_horizontal_blur), static_cast<void*>(s.host_blurred),
                    static_cast<void*>(s.host_strength_squared)})
        if (p)
            cudaFreeHost(p);
    for (void* p :
         {static_cast<void*>(s.device_input), static_cast<void*>(s.device_horizontal_blur),
          static_cast<void*>(s.device_blurred), static_cast<void*>(s.device_strength_squared),
          static_cast<void*>(s.device_mask)})
        if (p)
            cudaFree(p);
    for (cudaEvent_t e : {s.done, s.kernels_begin, s.kernels_end})
        if (e)
            cudaEventDestroy(e);
    if (s.stream)
        cudaStreamDestroy(s.stream);
    s = Slot{};
}

// Queues the fused kernel of F2 or F3 for one tile. F2 reads the precomputed horizontal blur.
template <int TileWidth, int TileHeight> void enqueue_fused(const Job& job, Slot& s) {
    static_assert((TileWidth + 2) * (TileHeight + 2) <= 1024,
                  "the block of a tile exceeds 1024 threads");
    const dim3 block(TileWidth + 2, TileHeight + 2),
        grid(ceil_div(job.width, TileWidth), ceil_div(job.height, TileHeight));
    // The radius of the default sigma gets kernels with smaller shared-memory windows.
    const bool specialized = job.taps.r == kSpecializedRadius;
    if (job.variant == Variant::F2) {
        if (specialized)
            fused_v_sobel<TileWidth, TileHeight, kSpecializedRadius>
                <<<grid, block, 0, s.stream>>>(s.device_horizontal_blur, s.device_mask, job.width,
                                               job.height, job.taps, job.threshold_squared);
        else
            fused_v_sobel<TileWidth, TileHeight>
                <<<grid, block, 0, s.stream>>>(s.device_horizontal_blur, s.device_mask, job.width,
                                               job.height, job.taps, job.threshold_squared);
    } else if (specialized) {
        fused_all<TileWidth, TileHeight, kSpecializedRadius><<<grid, block, 0, s.stream>>>(
            s.device_input, s.device_mask, job.width, job.height, job.taps, job.threshold_squared);
    } else {
        fused_all<TileWidth, TileHeight><<<grid, block, 0, s.stream>>>(
            s.device_input, s.device_mask, job.width, job.height, job.taps, job.threshold_squared);
    }
}

// Picks the compiled kernel for the tile of the job; every size of kTiles must have a line here.
inline void enqueue_fused(const Job& job, Slot& s) {
    const auto is = [&](int w, int h) { return job.tile.width == w && job.tile.height == h; };
    if (is(32, 16))
        return enqueue_fused<32, 16>(job, s);
    if (is(16, 16))
        return enqueue_fused<16, 16>(job, s);
    if (is(32, 8))
        return enqueue_fused<32, 8>(job, s);
    if (is(64, 8))
        return enqueue_fused<64, 8>(job, s);
    throw std::invalid_argument("no kernel compiled for the tile " + tile_name(job.tile));
}

// Queues the upload of host_input and the kernels of the variant in the stream of the slot and returns
// at once. The stream runs its work in order, so no synchronization is needed between the stages.
inline void enqueue_compute(const Job& job, Slot& s) {
    const int width = job.width, height = job.height;
    const Taps& t = job.taps;
    const std::size_t n = std::size_t(width) * height;
    const dim3 block(32, 8);
    const dim3 grid(ceil_div(width, 32), ceil_div(height, 8));
    const cudaStream_t st = s.stream;

    const auto h2d = [&](void* dst, const void* src, std::size_t bytes) {
        check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, st));
    };
    const auto d2h = [&](void* dst, const void* src, std::size_t bytes) {
        check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, st));
    };

    s.downloading = false;
    h2d(s.device_input, s.host_input, n);
    check(cudaEventRecord(s.kernels_begin, st));
    switch (job.variant) {
        case Variant::R: // after every stage the data travel to the host and back
            gauss_h<<<grid, block, 0, st>>>(s.device_input, s.device_horizontal_blur, width, height,
                                            t);
            d2h(s.host_horizontal_blur, s.device_horizontal_blur, 2 * n);
            h2d(s.device_horizontal_blur, s.host_horizontal_blur, 2 * n);
            gauss_v<<<grid, block, 0, st>>>(s.device_horizontal_blur, s.device_blurred, width,
                                            height, t);
            d2h(s.host_blurred, s.device_blurred, n);
            h2d(s.device_blurred, s.host_blurred, n);
            sobel<<<grid, block, 0, st>>>(s.device_blurred, s.device_strength_squared, width,
                                          height);
            d2h(s.host_strength_squared, s.device_strength_squared, 4 * n);
            h2d(s.device_strength_squared, s.host_strength_squared, 4 * n);
            threshold<<<grid, block, 0, st>>>(s.device_strength_squared, s.device_mask, width,
                                              height, job.threshold_squared);
            break;
        case Variant::S: // the intermediate buffers stay on the GPU
            gauss_h<<<grid, block, 0, st>>>(s.device_input, s.device_horizontal_blur, width, height,
                                            t);
            gauss_v<<<grid, block, 0, st>>>(s.device_horizontal_blur, s.device_blurred, width,
                                            height, t);
            sobel<<<grid, block, 0, st>>>(s.device_blurred, s.device_strength_squared, width,
                                          height);
            threshold<<<grid, block, 0, st>>>(s.device_strength_squared, s.device_mask, width,
                                              height, job.threshold_squared);
            break;
        case Variant::F1:
            gauss_h<<<grid, block, 0, st>>>(s.device_input, s.device_horizontal_blur, width, height,
                                            t);
            gauss_v<<<grid, block, 0, st>>>(s.device_horizontal_blur, s.device_blurred, width,
                                            height, t);
            sobel_threshold<<<grid, block, 0, st>>>(s.device_blurred, s.device_mask, width, height,
                                                    job.threshold_squared);
            break;
        case Variant::F2:
            gauss_h<<<grid, block, 0, st>>>(s.device_input, s.device_horizontal_blur, width, height,
                                            t);
            enqueue_fused(job, s);
            break;
        case Variant::F3:
            enqueue_fused(job, s);
            break;
    }
    check(cudaGetLastError()); // a kernel that could not be launched reports it here
    check(cudaEventRecord(s.kernels_end, st));
}

// Queues the download of the mask to host_mask and records `done`, which marks the end of the frame.
// It is separate from enqueue_compute because of the order of copies: a GPU with one copy engine
// runs the copies of all streams in the order they were queued, so a download that still waits for
// its kernels holds back the uploads queued after it. Queuing it after the next frame's upload
// lets that upload run while the kernels of this frame compute.
inline void enqueue_download(const Job& job, Slot& s) {
    check(cudaMemcpyAsync(s.host_mask, s.device_mask, std::size_t(job.width) * job.height,
                          cudaMemcpyDeviceToHost, s.stream));
    check(cudaEventRecord(s.done, s.stream));
    s.downloading = true;
}

// The whole frame at once, for callers that wait for every frame before the next one.
inline void enqueue_frame(const Job& job, Slot& s) {
    enqueue_compute(job, s);
    enqueue_download(job, s);
}
