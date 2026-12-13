#include <gtest/gtest.h>

#include <cstdint>
#include <tuple>

#include "pipeline/pipeline.hpp"
#include "reference.hpp"

// Every engine reuses the row functions of the reference engine, so these tests check only how
// it splits the work: its mask must equal the sequential one byte for byte.
namespace {

class EngineConformance : public testing::TestWithParam<std::tuple<EngineFn, Case>> {};

TEST_P(EngineConformance, MaskEqualsSequentialReference) {
    const auto [engine, c] = GetParam();
    const Image<uint8_t> in = random_image(c.width, c.height, 2024);
    const Params params = make_params(c.sigma, c.radius, c.threshold);
    Workspace ws(c.width, c.height);
    Image<uint8_t> reference(c.width, c.height), mask(c.width, c.height);

    process_frame_seq(params, in.view(), reference.view(), ws);
    engine(params, in.view(), mask.view(), ws);
    EXPECT_EQ(mask.pixels, reference.pixels);
}

#ifdef PIPELINE_HAVE_OPENMP
INSTANTIATE_TEST_SUITE_P(Omp, EngineConformance,
                         testing::Combine(testing::Values(process_frame_omp),
                                          testing::ValuesIn(kCases)),
                         [](const auto& info) { return case_name(std::get<1>(info.param)); });
#else
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(EngineConformance);
#endif

} // namespace
