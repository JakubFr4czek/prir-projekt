// GPU version of the program: reads a directory of PGM frames, computes the mask of every frame on
// the GPU and saves it under mask_name.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "frame_pipeline.hpp"
#include "pipeline/pgm.hpp"

namespace {

namespace fs = std::filesystem;

struct Options {
    fs::path input;
    fs::path output;
    Variant variant = Variant::S;
    int slots = 1;
    std::string sigma = "1";
    Params params;
};

std::runtime_error usage_error(const std::string& problem) {
    return std::runtime_error(problem +
                              "\nusage: pipeline_cuda --input <directory of PGM frames> --output <directory>"
                              "\n                     [--variant R|S|F1|F2|F3] [--slots 1] [--sigma 1]"
                              "\n                     [--radius ceil(3*sigma)] [--threshold 100]");
}

// Every option is followed by exactly one value.
Options parse_options(int argc, char** argv) {
    Options options;
    std::optional<std::string> radius;  // without it the radius is ceil(3σ)
    std::string threshold = "100";
    for (int i = 1; i < argc; i += 2) {
        const std::string name = argv[i];
        if (i + 1 == argc) throw usage_error("missing value for " + name);
        const std::string value = argv[i + 1];
        if (name == "--input") {
            options.input = value;
        } else if (name == "--output") {
            options.output = value;
        } else if (name == "--variant") {
            bool known = false;
            for (Variant v : {Variant::R, Variant::S, Variant::F1, Variant::F2, Variant::F3})
                if (value == variant_name(v)) {
                    options.variant = v;
                    known = true;
                    break;
                }
            if (!known) throw usage_error("unknown variant " + value + " (available: R, S, F1, F2, F3)");
        } else if (name == "--slots") {
            std::size_t used = 0;
            try {
                options.slots = std::stoi(value, &used);
            } catch (const std::logic_error&) {
                used = 0;
            }
            if (used == 0 || used != value.size() || options.slots < 1 || options.slots > 8)
                throw usage_error("--slots must be an integer in 1..8");
        } else if (name == "--sigma") {
            options.sigma = value;
        } else if (name == "--radius") {
            radius = value;
        } else if (name == "--threshold") {
            threshold = value;
        } else {
            throw usage_error("unknown option " + name);
        }
    }
    if (options.input.empty() || options.output.empty())
        throw usage_error("--input and --output are required");
    try {
        options.params = parse_params(options.sigma, radius, threshold);
    } catch (const std::invalid_argument& error) {
        throw usage_error(error.what());
    }
    return options;
}

// Several slots keep several frames in flight, each in its own stream, so that one frame can be
// copied while the kernels compute another. One slot means no overlap and serves as the reference.
// Frame j goes to slot j % slots and the frames are collected in that order; the mask still goes
// under the number stored in the slot. Queue policy: no frame is dropped; a frame waits until its
// slot is free.
void write_masks(const Options& options) {
    const auto frames = list_frames(options.input);
    if (frames.empty()) throw std::runtime_error(options.input.string() + " contains no PGM frames");
    // Masks are PGM files too, so in the input directory they would be read as frames next time.
    if (fs::exists(options.output) && fs::equivalent(options.output, options.input))
        throw usage_error("--output must not be the input directory");
    fs::create_directories(options.output);

    // All frames are read before the clock starts, so that disk reads are not measured.
    std::vector<Image<uint8_t>> images;
    for (const fs::path& frame : frames) {
        images.push_back(read_pgm(frame));
        if (images.back().width != images.front().width || images.back().height != images.front().height)
            throw std::runtime_error(frame.string() + " differs in size from the first frame");
    }
    const int W = images.front().width, H = images.front().height;
    const int N = int(images.size());
    const std::size_t n = std::size_t(W) * H;
    const Job job = make_job(options.params, W, H, options.variant);

    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0));
    std::cout << prop.name << ": copy engines = " << prop.asyncEngineCount << '\n';

    std::vector<Slot> slots(std::size_t(options.slots));
    // Latency from the moment a frame was queued until it is collected; it includes waiting behind
    // the host work of the neighbouring frames.
    double worst_latency = 0;
    // Waits for the frame in the slot and saves its mask under the frame's number.
    const auto collect = [&](Slot& s) {
        if (!s.downloading) enqueue_download(job, s);
        check(cudaEventSynchronize(s.done));
        worst_latency = std::max(worst_latency, ms_between(s.available, Clock::now()));
        write_pgm(options.output / mask_name(std::size_t(s.frame)),
                  ImageView<const uint8_t>{s.hostOut, W, H, W});
        s.frame = -1;
        s.downloading = false;
    };

    Clock::time_point start, end;
    try {
        for (Slot& s : slots) create_slot(s, n);
        start = Clock::now();
        Slot* previous = nullptr;
        for (int j = 0; j < N; ++j) {
            Slot& s = slots[std::size_t(j % options.slots)];
            // hostIn is overwritten only after `done` confirmed the end of the slot's previous frame.
            if (s.frame >= 0) collect(s);
            std::memcpy(s.hostIn, images[std::size_t(j)].pixels.data(), n);
            s.frame = j;
            s.available = Clock::now();
            enqueue_compute(job, s);
            // The previous frame's download is queued only now, behind this frame's upload.
            if (previous && previous != &s && !previous->downloading)
                enqueue_download(job, *previous);
            previous = &s;
        }
        for (int j = N - options.slots; j < N; ++j)
            if (j >= 0) collect(slots[std::size_t(j % options.slots)]);
        end = Clock::now();
    } catch (...) {
        cudaDeviceSynchronize();  // other slots may still copy into their buffers
        for (Slot& s : slots) free_slot(s);
        throw;
    }
    for (Slot& s : slots) free_slot(s);

    const double seconds = ms_between(start, end) / 1000;
    std::cout << "wrote " << N << " masks to " << options.output.string() << " (variant "
              << variant_name(options.variant) << ", slots " << options.slots << ", sigma " << options.sigma
              << ", radius " << options.params.radius << ", threshold " << options.params.threshold << ")\n"
              << seconds << " s, " << N / seconds << " FPS, largest latency " << worst_latency << " ms\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        write_masks(parse_options(argc, argv));
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "pipeline_cuda: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
