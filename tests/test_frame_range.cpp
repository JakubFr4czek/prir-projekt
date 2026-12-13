#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "pipeline/pipeline.hpp"

namespace {

// Splits n frames between `size` processes and checks that the ranges are consecutive, that they
// cover 0..n-1 and therefore that every frame belongs to exactly one process.
void expect_each_frame_once(int size, int64_t n) {
    std::vector<int> owners(std::size_t(n), 0);
    int64_t next = 0;
    for (int rank = 0; rank < size; ++rank) {
        const FrameRange r = frame_range(rank, size, n);
        EXPECT_EQ(r.begin, next) << "rank " << rank;
        EXPECT_LE(r.begin, r.end) << "rank " << rank;
        for (int64_t i = r.begin; i < r.end; ++i)
            ++owners[std::size_t(i)];
        next = r.end;
    }
    EXPECT_EQ(next, n);
    for (int64_t i = 0; i < n; ++i)
        EXPECT_EQ(owners[std::size_t(i)], 1) << "frame " << i;
}

TEST(FrameRange, EveryFrameGoesToExactlyOneProcess) {
    expect_each_frame_once(4, 60); // divides evenly
    expect_each_frame_once(4, 61); // n % p != 0
    expect_each_frame_once(7, 100);
    expect_each_frame_once(1, 5);
}

// With more processes than frames some processes get none, but no frame is lost or repeated.
TEST(FrameRange, MoreProcessesThanFrames) {
    expect_each_frame_once(8, 3);
    expect_each_frame_once(4, 0);
}

} // namespace
