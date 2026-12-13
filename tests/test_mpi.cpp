// Run by ctest under `mpirun -n 4`. It checks what a single process cannot show: that every
// process receives the same weights and that the frame ranges of all processes add up to the batch.
#include <gtest/gtest.h>
#include <mpi.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include "pipeline/pipeline.hpp"

namespace {

int process_rank() {
    int r = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &r);
    return r;
}

int process_count() {
    int s = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &s);
    return s;
}

// The weights are broadcast as raw bytes, as in pipeline_mpi, and then gathered from every
// process: all copies must equal the weights rank 0 computed.
TEST(Mpi, BroadcastWeightsAreIdenticalOnEveryProcess) {
    const Params computed = make_params(2.0, 6, 100);
    Params params;
    if (process_rank() == 0)
        params = computed;
    MPI_Bcast(&params, sizeof(params), MPI_BYTE, 0, MPI_COMM_WORLD);

    std::vector<Params> all(static_cast<std::size_t>(process_count()));
    MPI_Allgather(&params, sizeof(params), MPI_BYTE, all.data(), sizeof(params), MPI_BYTE,
                  MPI_COMM_WORLD);
    for (int r = 0; r < process_count(); ++r) {
        EXPECT_EQ(all[std::size_t(r)].radius, computed.radius) << "rank " << r;
        EXPECT_EQ(all[std::size_t(r)].threshold, computed.threshold) << "rank " << r;
        EXPECT_EQ(all[std::size_t(r)].q, computed.q) << "rank " << r;
    }
}

// Each process takes its own range; together they must cover all N frames, also when N is not a
// multiple of the number of processes or is smaller than it.
TEST(Mpi, FrameRangesOfAllProcessesSumToBatch) {
    for (int64_t n : {60, 61, 3, 0}) {
        const FrameRange r = frame_range(process_rank(), process_count(), n);
        const int64_t count = r.end - r.begin;
        int64_t total = 0;
        MPI_Allreduce(&count, &total, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);
        EXPECT_EQ(total, n) << "n = " << n;
    }
}

} // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    testing::InitGoogleTest(&argc, argv);
    const int result = RUN_ALL_TESTS();
    // A failure on any process must fail the whole run, so the worst result is shared.
    int worst = 0;
    MPI_Allreduce(&result, &worst, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    MPI_Finalize();
    return worst;
}
