#pragma once

#include <cstdint>
#include <random>
#include <string>

#include "pipeline/pipeline.hpp"

// Helpers shared by the tests of the filters and of the engines.

// Image sizes and filter settings on which every parallel engine must match the reference engine:
// single pixels, single rows and columns, a radius larger than the image, a threshold of 0, the
// largest radius across several GPU tiles and frames whose sizes do not divide into blocks of rows
// or GPU thread blocks.
struct Case {
    int width, height;
    double sigma;
    int radius;
    uint32_t threshold;
};

inline const Case kCases[] = {
    {1, 1, 1.0, 3, 100},   {1, 37, 1.0, 3, 100},     {37, 1, 1.0, 3, 100}, {3, 2, 5.0, 15, 50},
    {9, 5, 1.0, 0, 399},   {16, 9, 1.0, 3, 0},       {64, 48, 2.0, 6, 60}, {641, 479, 1.0, 3, 100},
    {70, 40, 5.0, 15, 50}, {1279, 719, 1.0, 3, 100},
};

// Names a case after its size and parameters, e.g. 641x479_r3_t100.
inline std::string case_name(const Case& c) {
    return std::to_string(c.width) + "x" + std::to_string(c.height) + "_r" +
           std::to_string(c.radius) + "_t" + std::to_string(c.threshold);
}

inline Image<uint8_t> random_image(int w, int h, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> value(0, 255);
    Image<uint8_t> img(w, h);
    for (uint8_t& px : img.pixels)
        px = static_cast<uint8_t>(value(rng));
    return img;
}

// The 2D Gaussian blur computed directly, with the weight q[i] * q[j] for every neighbour and one
// rounding. It is slow but obviously correct, so it checks that splitting the blur into two passes
// changes nothing. It shares reflect101 with the code under test, whose own tests cover the border.
inline Image<uint8_t> reference_blur(const Params& p, GrayIn in) {
    const int r = p.radius;
    Image<uint8_t> blurred(in.width, in.height);
    for (int y = 0; y < in.height; ++y)
        for (int x = 0; x < in.width; ++x) {
            uint32_t sum = 0;
            for (int j = -r; j <= r; ++j)
                for (int i = -r; i <= r; ++i)
                    sum += p.q[i + r] * p.q[j + r] *
                           in.at(reflect101(x + i, in.width), reflect101(y + j, in.height));
            blurred.view().at(x, y) = static_cast<uint8_t>((sum + 32768u) >> 16);
        }
    return blurred;
}
