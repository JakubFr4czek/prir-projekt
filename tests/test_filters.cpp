#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <vector>

#include "pipeline/pipeline.hpp"
#include "reference.hpp"

namespace {

// Runs both passes of the Gaussian blur over the whole image.
Image<uint8_t> blur(const Params& p, GrayIn in, Image<uint16_t>* a_out = nullptr) {
    Image<uint16_t> horizontal_blur(in.width, in.height);
    Image<uint8_t> blurred(in.width, in.height);
    for (int y = 0; y < in.height; ++y)
        gauss_h_row(p, in, horizontal_blur.view(), y);
    for (int y = 0; y < in.height; ++y)
        gauss_v_row(p, horizontal_blur.view(), blurred.view(), y);
    if (a_out)
        *a_out = horizontal_blur;
    return blurred;
}

// One pixel of 255 in the middle of a 5×5 image, blurred with the weights [70, 116, 70], spreads
// its brightness over the neighbours while the total stays almost the same.
TEST(GaussBlur, ImpulseGivesExpectedImage) {
    Image<uint8_t> in(5, 5);
    in.view().at(2, 2) = 255;
    const Params p = make_params(1.0, 1, 0);

    Image<uint16_t> horizontal_blur;
    const Image<uint8_t> blurred = blur(p, in.view(), &horizontal_blur);

    const std::vector<uint16_t> middle_row_a(horizontal_blur.pixels.begin() + 2 * 5,
                                             horizontal_blur.pixels.begin() + 3 * 5);
    EXPECT_EQ(middle_row_a, (std::vector<uint16_t>{0, 17850, 29580, 17850, 0}));

    const std::vector<uint8_t> expected = {
        0, 0, 0, 0, 0, 0, 19, 32, 19, 0, 0, 32, 52, 32, 0, 0, 19, 32, 19, 0, 0, 0, 0, 0, 0,
    };
    EXPECT_EQ(blurred.pixels, expected);
}

// The weights sum to 256, so an image of one brightness must come out unchanged.
TEST(GaussBlur, ConstantImageStaysUnchanged) {
    for (const Params& p : {make_params(1.0, 1, 0), make_params(1.0, 3, 0), make_params(2.0, 6, 0),
                            make_params(3.0, 9, 0), make_params(1.0, 0, 0)}) {
        for (int value = 0; value <= 255; ++value) {
            Image<uint8_t> in(7, 5);
            for (uint8_t& px : in.pixels)
                px = static_cast<uint8_t>(value);
            const Image<uint8_t> blurred = blur(p, in.view());
            ASSERT_EQ(blurred.pixels, in.pixels) << "radius " << p.radius << ", value " << value;
        }
    }
}

// Two 1D passes must give exactly the direct 2D filter, including at the borders and when the
// radius is larger than the image.
TEST(GaussBlur, SeparablePassesMatchDirect2D) {
    const Params params[] = {make_params(1.0, 1, 0), make_params(1.0, 3, 0), make_params(2.0, 6, 0),
                             make_params(3.0, 9, 0), make_params(1.0, 0, 0)};
    const int sizes[][2] = {{2, 3}, {17, 11}, {40, 31}};
    unsigned seed = 1;
    for (const Params& p : params)
        for (const auto& size : sizes) {
            const Image<uint8_t> in = random_image(size[0], size[1], seed++);
            ASSERT_EQ(blur(p, in.view()).pixels, reference_blur(p, in.view()).pixels)
                << "radius " << p.radius << ", image " << size[0] << "x" << size[1];
        }
}

// In an image one pixel wide or high every neighbour along that side lies outside the image, and
// the radius can far exceed its size. Reading outside the buffer does not always crash, which is
// why this test should also be run in a build with -fsanitize=address.
TEST(GaussBlur, ThinImagesMatchDirect2D) {
    const Params params[] = {make_params(1.0, 1, 0), make_params(3.0, 9, 0),
                             make_params(5.0, kMaxRadius, 0)};
    const int sizes[][2] = {{1, 1}, {1, 9}, {9, 1}};
    unsigned seed = 1;
    for (const Params& p : params)
        for (const auto& size : sizes) {
            const Image<uint8_t> in = random_image(size[0], size[1], seed++);
            ASSERT_EQ(blur(p, in.view()).pixels, reference_blur(p, in.view()).pixels)
                << "radius " << p.radius << ", image " << size[0] << "x" << size[1];
        }
}

// D of the 3×3 neighbourhood given row by row, with the centre at n[1][1].
uint32_t sobel_of(const int (&n)[3][3]) {
    return sobel_d([&](int dx, int dy) { return n[1 + dy][1 + dx]; });
}

// D at (x, y) of a whole image, with neighbours outside it read through reflect101.
uint32_t sobel_at(GrayIn blurred, int x, int y) {
    return sobel_d([&](int dx, int dy) -> int {
        return blurred.at(reflect101(x + dx, blurred.width), reflect101(y + dy, blurred.height));
    });
}

TEST(Sobel, UniformNeighbourhoodGivesZero) {
    EXPECT_EQ(sobel_of({{20, 20, 20}, {20, 20, 20}, {20, 20, 20}}), 0u);
}

// gx = (-20 + 200) + 2 * (-20 + 200) + (-20 + 200) = 720 and gy = 0.
TEST(Sobel, VerticalEdgeGivesHorizontalChange) {
    EXPECT_EQ(sobel_of({{20, 20, 200}, {20, 20, 200}, {20, 20, 200}}), 518400u);
}

// The edge runs diagonally, so the change is equal in both directions: gx = gy = 540.
TEST(Sobel, DiagonalEdgeGivesBothChanges) {
    EXPECT_EQ(sobel_of({{20, 20, 20}, {20, 20, 200}, {20, 200, 200}}), 583200u);
}

// Column 0 is bright and the rest is dark. At x = 0 reflect101 reads column 1 for the missing
// column -1, so both sides are dark and D = 0; repeating the edge pixel would give D = 518,400.
// At x = 1 the same edge is seen from inside the image, which shows that it is really there.
TEST(Sobel, ReadsPixelsOutsideTheImageThroughReflect101) {
    Image<uint8_t> blurred(4, 3);
    for (int y = 0; y < blurred.height; ++y)
        for (int x = 0; x < blurred.width; ++x)
            blurred.view().at(x, y) = x == 0 ? 200 : 20;

    for (int y = 0; y < blurred.height; ++y) {
        EXPECT_EQ(sobel_at(blurred.view(), 0, y), 0u) << "y = " << y;
        EXPECT_EQ(sobel_at(blurred.view(), 1, y), 518400u) << "y = " << y;
    }
}

TEST(Sobel, GradientReadsPaddedRectangularView) {
    constexpr int width = 5, height = 3, stride = 8;
    Image<uint8_t> storage(stride, height);
    ImageView<uint8_t> input{storage.pixels.data(), width, height, stride};
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < stride; ++x)
            storage.view().at(x, y) = x < width ? 3 * x + 10 * y : 255;

    Image<int16_t> gx(width, height), gy(width, height);
    for (int y = 0; y < height; ++y) {
        sobel_gradient_row(input, gx.view(), gy.view(), y);
        for (int x = 0; x < width; ++x) {
            EXPECT_EQ(gx.view().at(x, y), x == 0 || x == width - 1 ? 0 : 24);
            EXPECT_EQ(gy.view().at(x, y), y == 0 || y == height - 1 ? 0 : 80);
        }
    }
}

// The same padded view as above: inside the image D = 24² + 80² = 6,976, in its corners D = 0 and
// on its other border pixels one of the changes is 0. A threshold between the two inner values
// keeps only the inner pixels, and the padding of the mask stays untouched.
TEST(Sobel, ThresholdReadsAndWritesPaddedViews) {
    constexpr int width = 5, height = 3, stride = 8;
    constexpr uint8_t padding = 0xAB;
    Image<uint8_t> storage(stride, height);
    ImageView<uint8_t> input{storage.pixels.data(), width, height, stride};
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < stride; ++x)
            storage.view().at(x, y) = x < width ? 3 * x + 10 * y : 255;

    Image<uint8_t> mask_storage(stride, height);
    std::fill(mask_storage.pixels.begin(), mask_storage.pixels.end(), padding);
    ImageView<uint8_t> mask{mask_storage.pixels.data(), width, height, stride};
    constexpr uint32_t threshold_squared = 80 * 80; // 24² + 80² > it > max(24², 80²)
    for (int y = 0; y < height; ++y) {
        sobel_threshold_row(threshold_squared, input, mask, y);
        for (int x = 0; x < width; ++x) {
            const bool inner = x > 0 && x < width - 1 && y > 0 && y < height - 1;
            EXPECT_EQ(mask.at(x, y), inner ? 255 : 0) << "x = " << x << ", y = " << y;
        }
        for (int x = width; x < stride; ++x)
            EXPECT_EQ(mask.row(y)[x], padding) << "x = " << x << ", y = " << y;
    }
}

TEST(Sobel, RowsOfAnEmptyImageWriteNothing) {
    uint8_t pixel = 7;
    const GrayIn input{&pixel, 0, 1, 0};
    ImageView<uint8_t> mask{&pixel, 0, 1, 0};
    ImageView<int16_t> gradient{nullptr, 0, 1, 0};
    sobel_threshold_row(0, input, mask, 0);
    sobel_gradient_row(input, gradient, gradient, 0);
    EXPECT_EQ(pixel, 7);
}

// Thresholds the edge strength of the whole image B with the threshold T.
Image<uint8_t> mask_of(uint32_t threshold, GrayIn blurred) {
    Image<uint8_t> mask(blurred.width, blurred.height);
    for (int y = 0; y < blurred.height; ++y)
        sobel_threshold_row(threshold * threshold, blurred, mask.view(), y);
    return mask;
}

// A step from 0 to 100 between columns 3 and 4, blurred with radius 0, which leaves it unchanged.
// Both columns next to the step get gx = 4 * 100 = 400, so D = 160,000 = 400². The comparison is
// strict, so T = 399 marks exactly those two columns and T = 400 marks nothing.
TEST(Threshold, VerticalStepRespectsStrictComparison) {
    Image<uint8_t> in(9, 5);
    for (int y = 0; y < in.height; ++y)
        for (int x = 0; x < in.width; ++x)
            in.view().at(x, y) = x < 4 ? 0 : 100;
    const Image<uint8_t> blurred = blur(make_params(1.0, 0, 0), in.view());

    const Image<uint8_t> below = mask_of(399, blurred.view());
    for (int y = 0; y < below.height; ++y)
        for (int x = 0; x < below.width; ++x)
            EXPECT_EQ(int(below.view().at(x, y)), x == 3 || x == 4 ? 255 : 0)
                << "x = " << x << ", y = " << y;

    const Image<uint8_t> at = mask_of(400, blurred.view());
    for (uint8_t m : at.pixels)
        EXPECT_EQ(int(m), 0);
}

// The mask is binary whatever the input, so random images are thresholded at several levels.
TEST(Threshold, MaskHoldsOnly0And255) {
    const Image<uint8_t> blurred = random_image(23, 17, 7);
    for (uint32_t threshold : {0u, 50u, 100u, 400u, 1000u}) {
        const Image<uint8_t> mask = mask_of(threshold, blurred.view());
        for (uint8_t m : mask.pixels)
            ASSERT_TRUE(m == 0 || m == 255) << "T = " << threshold << ", value " << int(m);
    }
}

} // namespace
