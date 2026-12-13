#include <cstddef>
#include <cstring>

#include "frame_pipeline.hpp"

// The slot lives as long as the process and grows when a larger frame arrives, because the tests
// pass frames of many sizes.
void process_frame_cuda(Variant v, const Params& p, GrayIn in, GrayOut mask, TileSize tile) {
    static Slot slot;
    static std::size_t allocated = 0;

    const int W = in.width, H = in.height;
    const std::size_t n = std::size_t(W) * H;
    if (n > allocated) {
        free_slot(slot);
        allocated = 0;  // stays 0 if create_slot fails, so the next call allocates again
        create_slot(slot, n);
        allocated = n;
    }

    if (in.stride == W) {
        std::memcpy(slot.hostIn, in.data, n);
    } else {
        for (int y = 0; y < H; ++y)
            std::memcpy(slot.hostIn + std::size_t(y) * W, in.row(y), W);
    }
    enqueue_frame(make_job(p, W, H, v, tile), slot);
    check(cudaEventSynchronize(slot.done));
    if (mask.stride == W) {
        std::memcpy(mask.data, slot.hostOut, n);
    } else {
        for (int y = 0; y < H; ++y)
            std::memcpy(mask.row(y), slot.hostOut + std::size_t(y) * W, W);
    }
}
