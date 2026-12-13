#include <cstddef>
#include <cstring>

#include "frame_pipeline.hpp"

// The slot lives as long as the process and grows when a larger frame arrives, because the tests
// pass frames of many sizes.
void process_frame_cuda(Variant v, const Params& p, GrayIn in, GrayOut mask, TileSize tile) {
    static Slot slot;
    static std::size_t allocated = 0;

    const int width = in.width, height = in.height;
    const std::size_t n = std::size_t(width) * height;
    if (n > allocated) {
        free_slot(slot);
        allocated = 0; // stays 0 if create_slot fails, so the next call allocates again
        create_slot(slot, n);
        allocated = n;
    }

    if (in.stride == width) {
        std::memcpy(slot.host_input, in.data, n);
    } else {
        for (int y = 0; y < height; ++y)
            std::memcpy(slot.host_input + std::size_t(y) * width, in.row(y), width);
    }
    enqueue_frame(make_job(p, width, height, v, tile), slot);
    check(cudaEventSynchronize(slot.done));
    if (mask.stride == width) {
        std::memcpy(mask.data, slot.host_mask, n);
    } else {
        for (int y = 0; y < height; ++y)
            std::memcpy(mask.row(y), slot.host_mask + std::size_t(y) * width, width);
    }
}
