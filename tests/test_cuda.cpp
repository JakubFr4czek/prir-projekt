#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <string>
#include <tuple>

#include "pipeline/engine_cuda.hpp"
#include "pipeline/pipeline.hpp"
#include "reference.hpp"

// The same check as EngineConformance for the CPU engines: on every case the GPU mask must equal
// the mask of the sequential reference engine, in every variant and with every tile.
namespace {

void expect_reference_mask(Variant variant, TileSize tile, const Case& c) {
    const Image<uint8_t> in = random_image(c.width, c.height, 2024);
    const Params params = make_params(c.sigma, c.radius, c.threshold);
    Workspace ws(c.width, c.height);
    Image<uint8_t> reference(c.width, c.height), mask(c.width, c.height);

    process_frame_seq(params, in.view(), reference.view(), ws);
    process_frame_cuda(variant, params, in.view(), mask.view(), tile);
    EXPECT_EQ(mask.pixels, reference.pixels);
}

class CudaConformance : public testing::TestWithParam<std::tuple<Variant, Case>> {};

TEST(CudaStrides, HandlesIndependentInputAndOutputPadding) {
    constexpr int width = 37, height = 19;
    constexpr uint8_t padding = 0xAB;
    const Params params = make_params(1.0, 3, 100);
    Workspace ws(width, height);
    Image<uint8_t> reference(width, height);
    for (int input_stride : {width, width + 5}) {
        const auto input = random_image(input_stride, height, 2024);
        const GrayIn in{input.pixels.data(), width, height, input_stride};
        process_frame_seq(params, in, reference.view(), ws);
        for (int output_stride : {width, width + 7}) {
            SCOPED_TRACE(testing::Message()
                         << "input stride " << input_stride << ", output stride " << output_stride);
            Image<uint8_t> storage(output_stride, height);
            std::fill(storage.pixels.begin(), storage.pixels.end(), padding);
            const GrayOut mask{storage.pixels.data(), width, height, output_stride};
            process_frame_cuda(Variant::R, params, in, mask, kTiles[0]);
            for (int y = 0; y < height; ++y) {
                for (int x = 0; x < width; ++x)
                    ASSERT_EQ(mask.at(x, y), reference.view().at(x, y));
                for (int x = width; x < output_stride; ++x)
                    ASSERT_EQ(mask.row(y)[x], padding);
            }
        }
    }
}

TEST_P(CudaConformance, MaskEqualsSequentialReference) {
    const auto [variant, c] = GetParam();
    expect_reference_mask(variant, kTiles[0], c);
}

INSTANTIATE_TEST_SUITE_P(Gpu, CudaConformance,
                         testing::Combine(testing::Values(Variant::R, Variant::S, Variant::F1,
                                                          Variant::F2, Variant::F3),
                                          testing::ValuesIn(kCases)),
                         [](const auto& info) {
                             return std::string(variant_name(std::get<0>(info.param))) + "_" +
                                    case_name(std::get<1>(info.param));
                         });

// The other tile sizes of the fused variants; each one splits the image and its margins differently.
class CudaTiles : public testing::TestWithParam<std::tuple<Variant, TileSize, Case>> {};

TEST_P(CudaTiles, MaskEqualsSequentialReference) {
    const auto [variant, tile, c] = GetParam();
    expect_reference_mask(variant, tile, c);
}

INSTANTIATE_TEST_SUITE_P(Gpu, CudaTiles,
                         testing::Combine(testing::Values(Variant::F2, Variant::F3),
                                          testing::ValuesIn(std::begin(kTiles) + 1,
                                                            std::end(kTiles)),
                                          testing::ValuesIn(kCases)),
                         [](const auto& info) {
                             return std::string(variant_name(std::get<0>(info.param))) + "_" +
                                    tile_name(std::get<1>(info.param)) + "_" +
                                    case_name(std::get<2>(info.param));
                         });

} // namespace
