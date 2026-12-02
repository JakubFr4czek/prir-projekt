#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <tuple>

#include "pipeline/engine_cuda.hpp"
#include "pipeline/pipeline.hpp"
#include "reference.hpp"

// The same check as EngineConformance for the CPU engines: on every case the GPU mask must equal
// the mask of the sequential reference engine, in every variant.
namespace {

class CudaConformance : public testing::TestWithParam<std::tuple<Variant, Case>> {};

TEST_P(CudaConformance, MaskEqualsSequentialReference) {
    const auto [variant, c] = GetParam();
    const Image<uint8_t> in = random_image(c.width, c.height, 2024);
    const Params params = make_params(c.sigma, c.radius, c.threshold);
    Workspace ws(c.width, c.height);
    Image<uint8_t> reference(c.width, c.height), mask(c.width, c.height);

    process_frame_seq(params, in.view(), reference.view(), ws);
    process_frame_cuda(variant, params, in.view(), mask.view());
    EXPECT_EQ(mask.pixels, reference.pixels);
}

INSTANTIATE_TEST_SUITE_P(Gpu, CudaConformance,
                         testing::Combine(
                             testing::Values(Variant::R, Variant::S, Variant::F1, Variant::F2, Variant::F3),
                             testing::ValuesIn(kCases)),
                         [](const auto& info) {
                             return std::string(variant_name(std::get<0>(info.param))) + "_" +
                                    case_name(std::get<1>(info.param));
                         });

}  // namespace
