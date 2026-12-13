#include <cstddef>
#include <cstdint>

#include "pipeline/pipeline.hpp"

void apply_overlay(RgbImage& frame, ImageView<const uint8_t> mask) {
    constexpr int alpha = 200; // opacity of the edge color on the scale 0..256
    constexpr uint8_t color[3] = {0, 255, 120};
    for (int y = 0; y < mask.height; ++y) {
        const uint8_t* m = mask.row(y);
        uint8_t* px = frame.rgb.data() + std::size_t(y) * frame.width * 3;
        for (int x = 0; x < mask.width; ++x, px += 3) {
            if (m[x] != 255)
                continue;
            for (int c = 0; c < 3; ++c)
                px[c] = static_cast<uint8_t>((px[c] * (256 - alpha) + color[c] * alpha + 128) >> 8);
        }
    }
}
