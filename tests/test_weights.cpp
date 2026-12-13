#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "pipeline/params.hpp"

namespace {

std::vector<uint32_t> weights(double sigma, int radius) {
    const Params p = make_params(sigma, radius, 0);
    return {p.q.begin(), p.q.begin() + 2 * p.radius + 1};
}

// Every engine relies on these exact numbers, so each reference row is checked in full.
TEST(GaussWeights, MatchReferenceTable) {
    struct Row {
        double sigma;
        int radius;
        std::vector<uint32_t> q;
    };
    const Row table[] = {
        {1.0, 1, {70, 116, 70}},
        {1.0, 3, {1, 14, 62, 102, 62, 14, 1}},
        {2.0, 6, {1, 2, 7, 16, 31, 45, 52, 45, 31, 16, 7, 2, 1}},
        {3.0, 9, {0, 1, 3, 4, 9, 14, 20, 28, 32, 34, 32, 28, 20, 14, 9, 4, 3, 1, 0}},
    };
    for (const Row& row : table) {
        SCOPED_TRACE(testing::Message() << "sigma " << row.sigma << ", radius " << row.radius);
        EXPECT_EQ(weights(row.sigma, row.radius), row.q);
    }
}

// Rounding errors are carried between weights, so the sum of 256 and the symmetry are checked
// also for settings outside the reference table, including the largest radius.
TEST(GaussWeights, SumTo256AndAreSymmetric) {
    const std::pair<double, int> settings[] = {{1.0, 1}, {1.0, 3}, {2.0, 6},  {3.0, 9},
                                               {0.5, 1}, {0.8, 3}, {5.0, 15}, {100.0, 15}};
    for (const auto& [sigma, radius] : settings) {
        SCOPED_TRACE(testing::Message() << "sigma " << sigma << ", radius " << radius);
        const std::vector<uint32_t> q = weights(sigma, radius);
        uint32_t sum = 0;
        for (uint32_t w : q)
            sum += w;
        EXPECT_EQ(sum, 256u);
        for (std::size_t i = 0; i < q.size(); ++i)
            EXPECT_EQ(q[i], q[q.size() - 1 - i]) << "i = " << i;
    }
}

// Command-line text: an empty radius follows from sigma as ceil(3σ), and every value must be a
// whole number within its range, so "3x" is not read as 3.
TEST(ParseParams, AcceptsValidTextAndRejectsTheRest) {
    EXPECT_EQ(parse_params("1", std::nullopt, "100").radius, 3);
    EXPECT_EQ(parse_params("0.5", std::nullopt, "100").radius, 2);
    const Params p = parse_params("2", "6", "60");
    EXPECT_EQ(p.radius, 6);
    EXPECT_EQ(p.threshold, 60u);
    EXPECT_EQ(p.q, make_params(2.0, 6, 60).q);
    // Limits that must still pass: the largest radius and threshold, and sigma 5, the largest one
    // whose ceil(3σ) fits; sigma 0 gives radius 0, which means no blur.
    EXPECT_EQ(parse_params("1", "15", "65535").radius, 15);
    EXPECT_EQ(parse_params("5", std::nullopt, "0").radius, 15);
    EXPECT_EQ(parse_params("0", std::nullopt, "0").radius, 0);

    const std::optional<std::string> none;
    for (const auto& [sigma, radius, threshold] : {std::tuple{"1x", none, "100"},
                                                   {"nan", none, "100"},
                                                   {"6", none, "100"},
                                                   {"-1", none, "100"},
                                                   {"1", "", "100"},
                                                   {"1", "3x", "100"},
                                                   {"1", "16", "100"},
                                                   {"1", "-1", "100"},
                                                   {"1", "3", "100.5"},
                                                   {"1", "3", "-1"},
                                                   {"1", "3", "65536"},
                                                   {"1e-200", "3", "100"}})
        EXPECT_THROW(parse_params(sigma, radius, threshold), std::invalid_argument)
            << sigma << " " << radius.value_or("(none)") << " " << threshold;
}

} // namespace
