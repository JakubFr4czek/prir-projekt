#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "pipeline/pipeline.hpp"

namespace {

// Mask values other than 255, including values close to it, must leave the pixel unchanged. The
// two pixels with mask 255 are blended with the edge color (0, 255, 120) at opacity 200/256:
// black becomes (0, 199, 94) and white (56, 255, 150).
TEST(Overlay, ChangesOnlyPixelsWithMask255) {
    Image<uint8_t> mask(3, 2);
    mask.pixels = {0, 1, 128, 254, 255, 255};
    RgbImage frame{
        {10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 0, 0, 0, 255, 255, 255}, 3, 2};

    apply_overlay(frame, mask.view());

    const std::vector<uint8_t> expected = {10,  20,  30,  40, 50,  60, 70, 80,  90,
                                           100, 110, 120, 0,  199, 94, 56, 255, 150};
    EXPECT_EQ(frame.rgb, expected);
}

} // namespace
