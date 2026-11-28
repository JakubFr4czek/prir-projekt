#pragma once

#include <cstdint>
#include <random>

#include "pipeline/pipeline.hpp"

// Helpers shared by the tests of the filters and of the whole engine.

inline Image<uint8_t> random_image(int w, int h, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> value(0, 255);
    Image<uint8_t> img(w, h);
    for (uint8_t& px : img.pixels) px = static_cast<uint8_t>(value(rng));
    return img;
}

// The 2D Gaussian blur computed directly, with the weight q[i] * q[j] for every neighbour and one
// rounding. It is slow but obviously correct, so it checks that splitting the blur into two passes
// changes nothing. It shares reflect101 with the code under test, whose own tests cover the border.
inline Image<uint8_t> reference_blur(const Params& p, GrayIn in) {
    const int r = p.radius;
    Image<uint8_t> B(in.width, in.height);
    for (int y = 0; y < in.height; ++y)
        for (int x = 0; x < in.width; ++x) {
            uint32_t sum = 0;
            for (int j = -r; j <= r; ++j)
                for (int i = -r; i <= r; ++i)
                    sum += p.q[i + r] * p.q[j + r] *
                           in.at(reflect101(x + i, in.width), reflect101(y + j, in.height));
            B.view().at(x, y) = static_cast<uint8_t>((sum + 32768u) >> 16);
        }
    return B;
}
