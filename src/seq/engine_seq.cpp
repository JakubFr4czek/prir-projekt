// Reference engine: readable code that the other engines must match. Sobel reads B through
// std::mdspan when the standard library has it and through ImageView otherwise (e.g. libstdc++ 13);
// both paths compute the same mask, which the tests check on each platform.
#include "pipeline/pipeline.hpp"

#include <cassert>
#include <version>
#if defined(__cpp_lib_mdspan) && __cpp_lib_mdspan >= 202207L
#include <array>
#include <mdspan>
#endif

namespace {

#if defined(__cpp_lib_mdspan) && __cpp_lib_mdspan >= 202207L
using Pixels = std::mdspan<const uint8_t, std::dextents<std::ptrdiff_t, 2>, std::layout_stride>;

Pixels pixels_of(GrayIn image) {
    // layout_stride requires positive strides; rows of an ImageView never overlap.
    assert(image.width > 0 && image.stride >= image.width);
    const Pixels::extents_type shape(image.height, image.width);
    const std::array<std::ptrdiff_t, 2> strides{image.stride, 1};
    return Pixels(image.data, Pixels::mapping_type(shape, strides));
}

// Reads the 3×3 neighbourhood of (x, y) in B for the Sobel filter, mirroring the pixels outside
// the image with reflect101.
auto neighbours(const Pixels& pixels, int x, int y) {
    const int height = static_cast<int>(pixels.extent(0));
    const int width = static_cast<int>(pixels.extent(1));
    return [&pixels, x, y, width, height](int dx, int dy) -> int {
        const int row = reflect101(y + dy, height);
        const int col = reflect101(x + dx, width);
        return pixels[row, col];
    };
}
#else
// Keep using ImageView when the host standard library lacks std::mdspan.
GrayIn pixels_of(GrayIn image) {
    assert(image.width > 0 && image.stride >= image.width);
    return image;
}

auto neighbours(GrayIn image, int x, int y) {
    return [image, x, y](int dx, int dy) -> int {
        return image.at(reflect101(x + dx, image.width), reflect101(y + dy, image.height));
    };
}
#endif

} // namespace

void gauss_h_row(const Params& p, GrayIn input, ImageView<uint16_t> horizontal_blur, int y) {
    const uint8_t* src = input.row(y);
    uint16_t* dst = horizontal_blur.row(y);
    for (int x = 0; x < input.width; ++x) {
        uint32_t sum = 0;
        for (int i = -p.radius; i <= p.radius; ++i)
            sum += p.q[i + p.radius] * src[reflect101(x + i, input.width)];
        dst[x] = static_cast<uint16_t>(sum); // at most 255 * 256 = 65,280
    }
}

void gauss_v_row(const Params& p, ImageView<const uint16_t> horizontal_blur, GrayOut blurred,
                 int y) {
    uint8_t* dst = blurred.row(y);
    for (int x = 0; x < horizontal_blur.width; ++x) {
        uint32_t sum = 0;
        for (int j = -p.radius; j <= p.radius; ++j)
            sum += p.q[j + p.radius] *
                   horizontal_blur.at(x, reflect101(y + j, horizontal_blur.height));
        dst[x] = static_cast<uint8_t>((sum + 32768u) >> 16); // the only rounding
    }
}

void sobel_threshold_row(uint32_t threshold_squared, GrayIn blurred, GrayOut mask, int y) {
    if (blurred.width == 0)
        return;
    const auto pixels = pixels_of(blurred);
    uint8_t* dst = mask.row(y);
    for (int x = 0; x < blurred.width; ++x) {
        const uint32_t d = sobel_d(neighbours(pixels, x, y));
        dst[x] = d > threshold_squared ? 255 : 0; // strict >, as the result contract requires
    }
}

void sobel_gradient_row(GrayIn blurred, ImageView<int16_t> gradient_x,
                        ImageView<int16_t> gradient_y, int y) {
    if (blurred.width == 0)
        return;
    const auto pixels = pixels_of(blurred);
    for (int x = 0; x < blurred.width; ++x) {
        const Gradient g = sobel_gradient(neighbours(pixels, x, y));
        gradient_x.at(x, y) = static_cast<int16_t>(g.gx);
        gradient_y.at(x, y) = static_cast<int16_t>(g.gy);
    }
}

void process_frame_seq(const Params& p, GrayIn in, GrayOut mask, Workspace& ws) {
    const int height = in.height;
    const uint32_t threshold_squared = p.threshold * p.threshold;
    for (int y = 0; y < height; ++y)
        gauss_h_row(p, in, ws.horizontal_blur.view(), y);
    for (int y = 0; y < height; ++y)
        gauss_v_row(p, ws.horizontal_blur.view(), ws.blurred.view(), y);
    for (int y = 0; y < height; ++y)
        sobel_threshold_row(threshold_squared, ws.blurred.view(), mask, y);
}
