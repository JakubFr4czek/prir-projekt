#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "pipeline/pipeline.hpp"
#include "reference.hpp"

// Tests of the whole reference engine. Most expected results are known in advance or come from a
// slow direct implementation below, because a bug shared by the engine and its building blocks
// would pass a comparison with those same blocks.
namespace {

// The weights [70, 116, 70] of sigma 1 and radius 1, used by the impulse tests.
const Params kSmallBlur = make_params(1.0, 1, 0);

Image<uint8_t> run(const Params& p, GrayIn in, Workspace& ws) {
    Image<uint8_t> mask(in.width, in.height);
    process_frame_seq(p, in, mask.view(), ws);
    return mask;
}

Image<uint8_t> run(const Params& p, const Image<uint8_t>& in) {
    Workspace ws(in.width, in.height);
    return run(p, in.view(), ws);
}

int count_edges(const Image<uint8_t>& mask) {
    int count = 0;
    for (uint8_t m : mask.pixels)
        count += m == 255;
    return count;
}

// A view with `padding` unused bytes after every row, filled with a value the filters must
// never read or write.
struct PaddedImage {
    std::vector<uint8_t> storage;
    ImageView<uint8_t> view;

    PaddedImage(int w, int h, int padding) : storage(std::size_t(w + padding) * h, 0xAB) {
        view = {storage.data(), w, h, w + padding};
    }
};

// Edge strength D of every pixel, with the Sobel kernels written out as tables.
std::vector<uint32_t> reference_strength(GrayIn blurred) {
    const int sx[3][3] = {{-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1}};
    const int sy[3][3] = {{-1, -2, -1}, {0, 0, 0}, {1, 2, 1}};
    std::vector<uint32_t> strength_squared;
    for (int y = 0; y < blurred.height; ++y)
        for (int x = 0; x < blurred.width; ++x) {
            int gx = 0, gy = 0;
            for (int j = -1; j <= 1; ++j)
                for (int i = -1; i <= 1; ++i) {
                    const int v = blurred.at(reflect101(x + i, blurred.width),
                                             reflect101(y + j, blurred.height));
                    gx += sx[j + 1][i + 1] * v;
                    gy += sy[j + 1][i + 1] * v;
                }
            strength_squared.push_back(static_cast<uint32_t>(gx * gx + gy * gy));
        }
    return strength_squared;
}

std::vector<uint8_t> reference_mask(const Params& p, GrayIn in) {
    const Image<uint8_t> blurred = reference_blur(p, in);
    std::vector<uint8_t> mask;
    for (uint32_t d : reference_strength(blurred.view()))
        mask.push_back(d > p.threshold * p.threshold ? 255 : 0);
    return mask;
}

// The weights sum to 256, so a constant image stays unchanged and has no edges, even at T = 0,
// because D = 0 is not greater than 0.
TEST(Pipeline, ConstantImagesStayUnchangedWithoutEdges) {
    for (int value : {0, 127, 255}) {
        Image<uint8_t> in(16, 9);
        for (uint8_t& px : in.pixels)
            px = static_cast<uint8_t>(value);
        Workspace ws(in.width, in.height);
        const Image<uint8_t> mask = run(make_params(1.0, 3, 0), in.view(), ws);
        EXPECT_EQ(ws.blurred.pixels, in.pixels) << "value " << value;
        EXPECT_EQ(count_edges(mask), 0) << "value " << value;
    }
}

// Radius 0 leaves the step from 0 to 100 unblurred. The columns on both sides of it get
// gx = 4 * 100, so D = 400² and the strict comparison marks them only for T below 400.
TEST(Pipeline, VerticalStepRespectsStrictThreshold) {
    Image<uint8_t> in(9, 5);
    for (int y = 0; y < 5; ++y)
        for (int x = 0; x < 9; ++x)
            in.view().at(x, y) = x < 4 ? 0 : 100;

    EXPECT_EQ(count_edges(run(make_params(1.0, 0, 399), in)), 10);
    EXPECT_EQ(count_edges(run(make_params(1.0, 0, 400), in)), 0);
    EXPECT_EQ(count_edges(run(make_params(1.0, 0, 401), in)), 0);
}

// The vertical step transposed: rows 3 and 4 become edges. Input and mask have padding after
// every row, so a mix-up of x and y or of width and stride shows up as a wrong mask.
TEST(Pipeline, HorizontalStepGivesTransposedMask) {
    PaddedImage in(5, 9, 3), mask(5, 9, 3);
    for (int y = 0; y < 9; ++y)
        for (int x = 0; x < 5; ++x)
            in.view.at(x, y) = y < 4 ? 0 : 100;

    for (uint32_t threshold : {399u, 400u, 401u}) {
        Workspace ws(5, 9);
        process_frame_seq(make_params(1.0, 0, threshold), in.view, mask.view, ws);
        for (int y = 0; y < 9; ++y)
            for (int x = 0; x < 5; ++x)
                EXPECT_EQ(int(mask.view.at(x, y)), threshold < 400 && (y == 3 || y == 4) ? 255 : 0)
                    << "T = " << threshold << ", x = " << x << ", y = " << y;
        for (int y = 0; y < 9; ++y)
            for (int x = 5; x < 8; ++x)
                ASSERT_EQ(mask.storage[std::size_t(y) * 8 + x], 0xAB);
    }
}

// Pixels with x + y = 8 and 9 lie on both sides of a diagonal step from 0 to 100. Inside the
// image each of them has gx = gy = 300, so D = 180,000 and the edge disappears between T = 424
// (424² = 179,776) and T = 425. The signs show which side is brighter.
TEST(Pipeline, DiagonalStepGivesSignedDerivativesAndStrength) {
    Image<uint8_t> in(9, 9), mirrored(9, 9), rotated(9, 9);
    for (int y = 0; y < 9; ++y)
        for (int x = 0; x < 9; ++x) {
            in.view().at(x, y) = x + y >= 9 ? 100 : 0;
            mirrored.view().at(x, y) = x + y >= 9 ? 0 : 100;
            rotated.view().at(x, y) = x - y >= 1 ? 100 : 0; // brighter to the right and above
        }

    for (uint32_t threshold : {423u, 424u, 425u}) {
        const Image<uint8_t> mask = run(make_params(1.0, 0, threshold), in);
        for (int y = 1; y < 8; ++y)
            for (int x = 1; x < 8; ++x)
                EXPECT_EQ(int(mask.view().at(x, y)),
                          threshold <= 424 && (x + y == 8 || x + y == 9) ? 255 : 0)
                    << "T = " << threshold << ", x = " << x << ", y = " << y;
    }

    // (4, 4) lies just before the step in all three images.
    struct Signs {
        const Image<uint8_t>* image;
        int gx, gy;
    };
    for (const Signs& s :
         {Signs{&in, 300, 300}, Signs{&mirrored, -300, -300}, Signs{&rotated, 300, -300}}) {
        Workspace ws(9, 9);
        run(make_params(1.0, 0, 0), s.image->view(), ws);
        Image<int16_t> gx(9, 9), gy(9, 9);
        for (int y = 0; y < 9; ++y)
            sobel_gradient_row(ws.blurred.view(), gx.view(), gy.view(), y);
        EXPECT_EQ(gx.view().at(4, 4), s.gx);
        EXPECT_EQ(gy.view().at(4, 4), s.gy);
    }
}

// One pixel of 255 blurred with [70, 116, 70]. Its blurred value is 255 * wx * wy / 65,536
// rounded once. Next to the left border, column 0 reads the impulse twice through reflect101,
// so its weight is 70 + 70 = 140.
TEST(Pipeline, ImpulseInCentreCornerAndNextToBorder) {
    struct Case {
        int x, y;
        std::vector<uint8_t> blurred;
    };
    const Case cases[] = {
        {2, 2, {0,  0, 0, 0,  0,  0,  19, 32, 19, 0, 0, 32, 52,
                32, 0, 0, 19, 32, 19, 0,  0,  0,  0, 0, 0}},
        {0, 0, {52, 32, 0, 0, 0, 32, 19, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}},
        {1, 2, {0, 0, 0,  0,  0,  38, 32, 19, 0, 0, 63, 52, 32,
                0, 0, 38, 32, 19, 0,  0,  0,  0, 0, 0,  0}},
    };
    for (const Case& c : cases) {
        Image<uint8_t> in(5, 5);
        in.view().at(c.x, c.y) = 255;
        Workspace ws(5, 5);
        run(kSmallBlur, in.view(), ws);
        EXPECT_EQ(ws.blurred.pixels, c.blurred) << "impulse at (" << c.x << ", " << c.y << ")";
    }
}

// The engine blurs in two 1D passes, which must equal the direct 2D filter exactly.
TEST(Pipeline, TwoPassesMatchDirect2DBlur) {
    const Image<uint8_t> in = random_image(31, 23, 3);
    for (const Params& p : {make_params(1.0, 1, 0), make_params(1.0, 3, 0), make_params(2.0, 6, 0),
                            make_params(3.0, 9, 0)}) {
        Workspace ws(in.width, in.height);
        run(p, in.view(), ws);
        EXPECT_EQ(ws.blurred.pixels, reference_blur(p, in.view()).pixels) << "radius " << p.radius;
    }
}

// Noise gives many combinations of values. The thresholds are chosen around the edge strength
// of sample pixels, at the exact root and one below and above it, where the strict comparison
// decides.
TEST(Pipeline, SeededNoiseMatchesReferenceNearThreshold) {
    const Image<uint8_t> in = random_image(64, 48, 12345);
    const Params blur = make_params(1.0, 3, 0);
    const std::vector<uint32_t> strength_squared =
        reference_strength(reference_blur(blur, in.view()).view());
    for (std::size_t k = 0; k < strength_squared.size(); k += 97) {
        const auto root = static_cast<uint32_t>(std::sqrt(double(strength_squared[k])));
        if (root == 0)
            continue; // root - 1 would not be a valid threshold
        for (uint32_t threshold : {root - 1, root, root + 1}) {
            const Params p = make_params(1.0, 3, threshold);
            ASSERT_EQ(run(p, in).pixels, reference_mask(p, in.view())) << "T = " << threshold;
        }
    }
}

// Images one pixel wide or high and images smaller than the filter make reflect101 fold the
// neighbourhood several times. Under -fsanitize=address this also shows reads outside the buffer.
TEST(Pipeline, TinyImagesMatchReference) {
    const int sizes[][2] = {{1, 1}, {1, 7}, {7, 1}, {3, 2}};
    unsigned seed = 1;
    for (const Params& p : {make_params(1.0, 3, 50), make_params(5.0, kMaxRadius, 50)})
        for (const auto& size : sizes) {
            const Image<uint8_t> in = random_image(size[0], size[1], seed++);
            EXPECT_EQ(run(p, in).pixels, reference_mask(p, in.view()))
                << "radius " << p.radius << ", image " << size[0] << "x" << size[1];
        }
}

// Odd sizes do not divide into the tiles of the parallel engines, and padding after every row
// checks that the engine respects the stride of both views.
TEST(Pipeline, OddSizesWithPaddingMatchReference) {
    const Params p = make_params(1.0, 3, 100);
    for (const auto& [w, h] : {std::pair{641, 479}, std::pair{1279, 719}}) {
        const Image<uint8_t> compact = random_image(w, h, unsigned(w));
        PaddedImage in(w, h, 7), mask(w, h, 5);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                in.view.at(x, y) = compact.view().at(x, y);

        Workspace ws(w, h);
        process_frame_seq(p, in.view, mask.view, ws);
        std::vector<uint8_t> result;
        for (int y = 0; y < h; ++y) {
            result.insert(result.end(), mask.view.row(y), mask.view.row(y) + w);
            for (int x = w; x < w + 5; ++x)
                ASSERT_EQ(mask.view.row(y)[x], 0xAB) << "padding written";
        }
        EXPECT_EQ(result, reference_mask(p, compact.view())) << w << "x" << h;
    }
}

// One Workspace serves a sequence of frames with an edge moving one column per frame. Every
// mask must belong to its own frame, so nothing may leak from the buffers of the previous one.
TEST(Pipeline, MovingEdgeAcrossFramesReusesBuffers) {
    const Params p = make_params(1.0, 3, 100);
    Workspace ws(32, 12);
    for (int edge = 4; edge < 28; ++edge) {
        Image<uint8_t> in(32, 12);
        for (int y = 0; y < 12; ++y)
            for (int x = 0; x < 32; ++x)
                in.view().at(x, y) = x < edge ? 20 : 220;
        const Image<uint8_t> mask = run(p, in.view(), ws);
        ASSERT_EQ(mask.pixels, reference_mask(p, in.view())) << "edge at column " << edge;
        ASSERT_EQ(int(mask.view().at(edge, 6)), 255) << "edge at column " << edge;
    }
}

} // namespace
