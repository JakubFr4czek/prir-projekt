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
    if (result != cudaSuccess) throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(result));
}

inline int ceil_div(int a, int b) { return (a + b - 1) / b; }

// Everything a frame needs besides its pixels.
struct Job {
    int W, H;
    Taps taps;
    uint32_t T2;
    Variant variant;
    TileSize tile;  // used by F2 and F3 only
};

inline Job make_job(const Params& p, int W, int H, Variant v, TileSize tile = kTiles[0]) {
    Job job{W, H, {}, p.threshold * p.threshold, v, tile};
    job.taps.r = p.radius;
    std::memcpy(job.taps.q, p.q.data(), sizeof(job.taps.q));
    return job;
}

// Resources of one frame in flight: GPU buffers, host memory and the stream its work goes to.
// Host memory is pinned (page-locked), which lets the GPU copy it without an extra staging copy.
struct Slot {
    uint8_t* hostIn = nullptr;
    uint8_t* hostOut = nullptr;
    uint8_t* I = nullptr;
    uint16_t* A = nullptr;
    uint8_t* B = nullptr;
    uint32_t* D = nullptr;
    uint8_t* M = nullptr;
    uint16_t* hostA = nullptr;  // used only by variant R
    uint8_t* hostB = nullptr;
    uint32_t* hostD = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t done = nullptr;
    cudaEvent_t kernels_begin = nullptr;  // around the kernels (in R also its copies), for the time C_i
    cudaEvent_t kernels_end = nullptr;
    int frame = -1;                // number of the frame in flight, -1 when the slot is free
    bool downloading = false;      // the download of that frame and `done` are queued
};

// All variants get the same allocations and kind of host memory, so that only the place of the
// data differs between them. `n` is the number of pixels of the largest frame.
inline void create_slot(Slot& s, std::size_t n) {
    check(cudaHostAlloc(reinterpret_cast<void**>(&s.hostIn), n, cudaHostAllocDefault));
    check(cudaHostAlloc(reinterpret_cast<void**>(&s.hostOut), n, cudaHostAllocDefault));
    check(cudaHostAlloc(reinterpret_cast<void**>(&s.hostA), 2 * n, cudaHostAllocDefault));
    check(cudaHostAlloc(reinterpret_cast<void**>(&s.hostB), n, cudaHostAllocDefault));
    check(cudaHostAlloc(reinterpret_cast<void**>(&s.hostD), 4 * n, cudaHostAllocDefault));
    check(cudaMalloc(reinterpret_cast<void**>(&s.I), n));
    check(cudaMalloc(reinterpret_cast<void**>(&s.A), 2 * n));
    check(cudaMalloc(reinterpret_cast<void**>(&s.B), n));
    check(cudaMalloc(reinterpret_cast<void**>(&s.D), 4 * n));
    check(cudaMalloc(reinterpret_cast<void**>(&s.M), n));
    check(cudaStreamCreate(&s.stream));
    check(cudaEventCreate(&s.done));
    check(cudaEventCreate(&s.kernels_begin));
    check(cudaEventCreate(&s.kernels_end));
}

// Releases what create_slot allocated; errors are ignored, because this also runs on error paths.
inline void free_slot(Slot& s) {
    for (void* p : {static_cast<void*>(s.hostIn), static_cast<void*>(s.hostOut), static_cast<void*>(s.hostA),
                    static_cast<void*>(s.hostB), static_cast<void*>(s.hostD)})
        if (p) cudaFreeHost(p);
    for (void* p : {static_cast<void*>(s.I), static_cast<void*>(s.A), static_cast<void*>(s.B),
                    static_cast<void*>(s.D), static_cast<void*>(s.M)})
        if (p) cudaFree(p);
    for (cudaEvent_t e : {s.done, s.kernels_begin, s.kernels_end})
        if (e) cudaEventDestroy(e);
    if (s.stream) cudaStreamDestroy(s.stream);
    s = Slot{};
}

// Queues the fused kernel of F2 or F3 for a tile of TW×TH pixels; A must already hold the
// horizontal blur for F2.
template <int TW, int TH>
void enqueue_fused(const Job& job, Slot& s) {
    static_assert((TW + 2) * (TH + 2) <= 1024, "the block of a tile exceeds 1024 threads");
    const dim3 block(TW + 2, TH + 2), grid(ceil_div(job.W, TW), ceil_div(job.H, TH));
    if (job.variant == Variant::F2)
        fused_v_sobel<TW, TH><<<grid, block, 0, s.stream>>>(s.A, s.M, job.W, job.H, job.taps, job.T2);
    else if (job.taps.r == 3)
        fused_all<TW, TH, 3><<<grid, block, 0, s.stream>>>(s.I, s.M, job.W, job.H, job.taps, job.T2);
    else
        fused_all<TW, TH><<<grid, block, 0, s.stream>>>(s.I, s.M, job.W, job.H, job.taps, job.T2);
}

// Picks the compiled kernel for the tile of the job; every size of kTiles must have a line here.
inline void enqueue_fused(const Job& job, Slot& s) {
    const auto is = [&](int w, int h) { return job.tile.w == w && job.tile.h == h; };
    if (is(32, 16)) return enqueue_fused<32, 16>(job, s);
    if (is(16, 16)) return enqueue_fused<16, 16>(job, s);
    if (is(32, 8)) return enqueue_fused<32, 8>(job, s);
    if (is(64, 8)) return enqueue_fused<64, 8>(job, s);
    throw std::invalid_argument("no kernel compiled for the tile " + tile_name(job.tile));
}

// Queues the upload of hostIn and the kernels of the variant in the stream of the slot and returns
// at once. The stream runs its work in order, so no synchronization is needed between the stages.
inline void enqueue_compute(const Job& job, Slot& s) {
    const int W = job.W, H = job.H;
    const Taps& t = job.taps;
    const std::size_t n = std::size_t(W) * H;
    const dim3 block(32, 8);
    const dim3 grid(ceil_div(W, 32), ceil_div(H, 8));
    const cudaStream_t st = s.stream;

    const auto h2d = [&](void* dst, const void* src, std::size_t bytes) {
        check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, st));
    };
    const auto d2h = [&](void* dst, const void* src, std::size_t bytes) {
        check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, st));
    };

    s.downloading = false;
    h2d(s.I, s.hostIn, n);
    check(cudaEventRecord(s.kernels_begin, st));
    switch (job.variant) {
        case Variant::R:  // after every stage the data travel to the host and back
            gauss_h<<<grid, block, 0, st>>>(s.I, s.A, W, H, t);
            d2h(s.hostA, s.A, 2 * n);
            h2d(s.A, s.hostA, 2 * n);
            gauss_v<<<grid, block, 0, st>>>(s.A, s.B, W, H, t);
            d2h(s.hostB, s.B, n);
            h2d(s.B, s.hostB, n);
            sobel<<<grid, block, 0, st>>>(s.B, s.D, W, H);
            d2h(s.hostD, s.D, 4 * n);
            h2d(s.D, s.hostD, 4 * n);
            threshold<<<grid, block, 0, st>>>(s.D, s.M, W, H, job.T2);
            break;
        case Variant::S:  // the intermediate buffers stay on the GPU
            gauss_h<<<grid, block, 0, st>>>(s.I, s.A, W, H, t);
            gauss_v<<<grid, block, 0, st>>>(s.A, s.B, W, H, t);
            sobel<<<grid, block, 0, st>>>(s.B, s.D, W, H);
            threshold<<<grid, block, 0, st>>>(s.D, s.M, W, H, job.T2);
            break;
        case Variant::F1:
            gauss_h<<<grid, block, 0, st>>>(s.I, s.A, W, H, t);
            gauss_v<<<grid, block, 0, st>>>(s.A, s.B, W, H, t);
            sobel_threshold<<<grid, block, 0, st>>>(s.B, s.M, W, H, job.T2);
            break;
        case Variant::F2:
            gauss_h<<<grid, block, 0, st>>>(s.I, s.A, W, H, t);
            enqueue_fused(job, s);
            break;
        case Variant::F3:
            enqueue_fused(job, s);
            break;
    }
    check(cudaGetLastError());  // a kernel that could not be launched reports it here
    check(cudaEventRecord(s.kernels_end, st));
}

// Queues the download of the mask to hostOut and records `done`, which marks the end of the frame.
// It is separate from enqueue_compute because of the order of copies: a GPU with one copy engine
// runs the copies of all streams in the order they were queued, so a download that still waits for
// its kernels holds back the uploads queued after it. Queuing it after the next frame's upload
// lets that upload run while the kernels of this frame compute.
inline void enqueue_download(const Job& job, Slot& s) {
    check(cudaMemcpyAsync(s.hostOut, s.M, std::size_t(job.W) * job.H, cudaMemcpyDeviceToHost, s.stream));
    check(cudaEventRecord(s.done, s.stream));
    s.downloading = true;
}

// The whole frame at once, for callers that wait for every frame before the next one.
inline void enqueue_frame(const Job& job, Slot& s) {
    enqueue_compute(job, s);
    enqueue_download(job, s);
}
