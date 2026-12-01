#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <tuple>

#include "pipeline/pipeline.hpp"
#include "reference.hpp"

// Every engine reuses the row functions of the reference engine, so these tests check only how
// it splits the work: its mask must equal the sequential one byte for byte. The cases cover the
// sizes from the reference engine tests, from single pixels to frames that do not divide evenly.
namespace {

struct Case {
    int width, height;
    double sigma;
    int radius;
    uint32_t threshold;
};

// Unused only in builds without any parallel engine.
[[maybe_unused]] const Case kCases[] = {
    {1, 1, 1.0, 3, 100},     {1, 37, 1.0, 3, 100},    {37, 1, 1.0, 3, 100},     {3, 2, 5.0, 15, 50},
    {9, 5, 1.0, 0, 399},     {16, 9, 1.0, 3, 0},      {64, 48, 2.0, 6, 60},     {641, 479, 1.0, 3, 100},
    {1279, 719, 1.0, 3, 100},
};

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

// Names the cases after their size and parameters, e.g. 641x479_r3_t100.
[[maybe_unused]] std::string case_name(const testing::TestParamInfo<EngineConformance::ParamType>& info) {
    const Case& c = std::get<1>(info.param);
    return std::to_string(c.width) + "x" + std::to_string(c.height) + "_r" + std::to_string(c.radius) +
           "_t" + std::to_string(c.threshold);
}

#ifdef PIPELINE_HAVE_OPENMP
INSTANTIATE_TEST_SUITE_P(Omp, EngineConformance,
                         testing::Combine(testing::Values(process_frame_omp), testing::ValuesIn(kCases)),
                         case_name);
#else
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(EngineConformance);
#endif

}  // namespace
