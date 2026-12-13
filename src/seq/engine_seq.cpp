// Reference engine: readable code without optimizations, which the other engines must match.
#include "pipeline/pipeline.hpp"

#include <version>
#if defined(__cpp_lib_mdspan) && __cpp_lib_mdspan >= 202207L
#include <array>
#include <mdspan>
#endif

namespace {

#if defined(__cpp_lib_mdspan) && __cpp_lib_mdspan >= 202207L
using Pixels = std::mdspan<const uint8_t, std::dextents<std::ptrdiff_t, 2>, std::layout_stride>;

Pixels pixels_of(GrayIn image) {
    const Pixels::extents_type shape(image.height, image.width);
    const std::array<std::ptrdiff_t, 2> strides{image.stride, 1};
    return Pixels(image.data, Pixels::mapping_type(shape, strides));
}

// Reads the 3×3 neighbourhood of (x, y) in B for the Sobel filter, mirroring the pixels outside
// the image with reflect101.
auto neighbours(const Pixels& pixels, int x, int y) {
    return [&pixels, x, y](int dx, int dy) -> int {
        const int row = reflect101(y + dy, static_cast<int>(pixels.extent(0)));
        const int col = reflect101(x + dx, static_cast<int>(pixels.extent(1)));
        return pixels[row, col];
    };
}
#else
// Keep using ImageView when the host standard library lacks std::mdspan.
GrayIn pixels_of(GrayIn image) { return image; }

auto neighbours(GrayIn image, int x, int y) {
    return [image, x, y](int dx, int dy) -> int {
        return image.at(reflect101(x + dx, image.width), reflect101(y + dy, image.height));
    };
}
#endif

}  // namespace

void gauss_h_row(const Params& p, GrayIn I, ImageView<uint16_t> A, int y) {
    const uint8_t* src = I.row(y);
    uint16_t* dst = A.row(y);
    for (int x = 0; x < I.width; ++x) {
        uint32_t sum = 0;
        for (int i = -p.radius; i <= p.radius; ++i)
            sum += p.q[i + p.radius] * src[reflect101(x + i, I.width)];
        dst[x] = static_cast<uint16_t>(sum);  // at most 255 * 256 = 65,280
    }
}

void gauss_v_row(const Params& p, ImageView<const uint16_t> A, GrayOut B, int y) {
    uint8_t* dst = B.row(y);
    for (int x = 0; x < A.width; ++x) {
        uint32_t sum = 0;
        for (int j = -p.radius; j <= p.radius; ++j)
            sum += p.q[j + p.radius] * A.at(x, reflect101(y + j, A.height));
        dst[x] = static_cast<uint8_t>((sum + 32768u) >> 16);  // the only rounding
    }
}

void sobel_threshold_row(uint32_t T2, GrayIn B, GrayOut M, int y) {
    if (B.width == 0) return;
    const auto pixels = pixels_of(B);
    uint8_t* dst = M.row(y);
    for (int x = 0; x < B.width; ++x) {
        const uint32_t d = sobel_d(neighbours(pixels, x, y));
        dst[x] = d > T2 ? 255 : 0;  // strict >, as the result contract requires
    }
}

void sobel_gradient_row(GrayIn B, ImageView<int16_t> GX, ImageView<int16_t> GY, int y) {
    if (B.width == 0) return;
    const auto pixels = pixels_of(B);
    for (int x = 0; x < B.width; ++x) {
        const Gradient g = sobel_gradient(neighbours(pixels, x, y));
        GX.at(x, y) = static_cast<int16_t>(g.gx);
        GY.at(x, y) = static_cast<int16_t>(g.gy);
    }
}

void process_frame_seq(const Params& p, GrayIn in, GrayOut mask, Workspace& ws) {
    const int H = in.height;
    const uint32_t T2 = p.threshold * p.threshold;
    for (int y = 0; y < H; ++y) gauss_h_row(p, in, ws.A.view(), y);
    for (int y = 0; y < H; ++y) gauss_v_row(p, ws.A.view(), ws.B.view(), y);
    for (int y = 0; y < H; ++y) sobel_threshold_row(T2, ws.B.view(), mask, y);
}
