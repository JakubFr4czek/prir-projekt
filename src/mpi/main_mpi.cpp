// Batch version: the frames of a directory are split between MPI processes, each of which computes
// its frames with the sequential engine and saves the masks under their frame numbers.
#include <mpi.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

#include "pipeline/pgm.hpp"
#include "pipeline/pipeline.hpp"

namespace {

namespace fs = std::filesystem;

// Number of machines the processes run on: processes sharing memory form one group per node,
// and the lowest rank of each group counts it.
int count_nodes(int rank) {
    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
    int node_rank = 0;
    MPI_Comm_rank(node, &node_rank);
    MPI_Comm_free(&node);
    const int leader = node_rank == 0 ? 1 : 0;
    int nodes = 0;
    MPI_Allreduce(&leader, &nodes, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    return nodes;
}

// The whole argument must be a finite number; std::stod alone would accept "3x" as 3.
double parse_number(const char* text) {
    std::size_t used = 0;
    double value = 0;
    try {
        value = std::stod(text, &used);
    } catch (const std::logic_error&) {
        used = 0;
    }
    if (used == 0 || text[used] != '\0' || !std::isfinite(value))
        throw std::runtime_error(std::string("not a number: ") + text);
    return value;
}

void run(int argc, char** argv, int rank, int size) {
    if (argc != 6)
        throw std::runtime_error("usage: pipeline_mpi <directory of PGM frames> <output directory> "
                                 "<sigma> <radius> <threshold>");

    // Only rank 0 computes the weights with exp(); the others receive the same bytes, because
    // Params holds plain fields only.
    Params params;
    if (rank == 0) {
        const double sigma = parse_number(argv[3]);
        const double radius = parse_number(argv[4]);
        const double threshold = parse_number(argv[5]);
        if (radius != std::floor(radius) || radius < 0 || radius > kMaxRadius)
            throw std::runtime_error("radius must be an integer in 0..15");
        if (threshold != std::floor(threshold) || threshold < 0 || threshold > 65535)
            throw std::runtime_error("threshold must be an integer in 0..65535");
        params = make_params(sigma, static_cast<int>(radius), static_cast<uint32_t>(threshold));
    }
    MPI_Bcast(&params, sizeof(params), MPI_BYTE, 0, MPI_COMM_WORLD);

    const auto frames = list_frames(argv[1]);
    if (frames.empty()) throw std::runtime_error(std::string(argv[1]) + " contains no PGM frames");
    const fs::path output = argv[2];
    if (rank == 0) fs::create_directories(output);
    MPI_Barrier(MPI_COMM_WORLD);

    const auto N = static_cast<int64_t>(frames.size());
    const FrameRange range = frame_range(rank, size, N);

    // Buffers are allocated once, outside the measured part.
    const auto first = read_pgm(frames.at(0));
    Workspace ws(first.width, first.height);
    Image<uint8_t> mask(first.width, first.height);

    MPI_Barrier(MPI_COMM_WORLD);
    const double t0 = MPI_Wtime();
    for (int64_t i = range.begin; i < range.end; ++i) {
        const auto in = read_pgm(frames[std::size_t(i)]);
        if (in.width != first.width || in.height != first.height)
            throw std::runtime_error(frames[std::size_t(i)].string() +
                                     " differs in size from the first frame");
        process_frame_seq(params, in.view(), mask.view(), ws);
        write_pgm(output / mask_name(std::size_t(i)), mask.view());
    }
    const double local = MPI_Wtime() - t0;

    // The batch is done when the slowest process is done. MPI clocks are local to each node, so
    // every process measures its own interval and only the durations are compared.
    double makespan = 0.0;
    MPI_Reduce(&local, &makespan, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    const int nodes = count_nodes(rank);
    if (rank == 0)
        std::cout << "frames " << N << ", processes " << size << ", nodes " << nodes << ", batch time "
                  << makespan << " s, " << double(N) / makespan << " FPS\n";
}

}  // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    try {
        run(argc, argv, rank, size);
    } catch (const std::exception& error) {
        // The other processes may wait in a collective call, so the whole job is stopped.
        std::cerr << "pipeline_mpi (rank " << rank << "): " << error.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }
    MPI_Finalize();
    return EXIT_SUCCESS;
}
