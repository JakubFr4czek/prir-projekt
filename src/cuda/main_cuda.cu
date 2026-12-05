// GPU version of the program: reads a directory of PGM frames, computes the mask of every frame on
// the GPU and saves it under mask_name. For now one slot holds one frame at a time.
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

#include "frame_pipeline.hpp"
#include "pipeline/pgm.hpp"

namespace {

namespace fs = std::filesystem;

struct Options {
    fs::path input;
    fs::path output;
    Variant variant = Variant::S;
    std::string sigma = "1";
    Params params;
};

std::runtime_error usage_error(const std::string& problem) {
    return std::runtime_error(problem +
                              "\nusage: pipeline_cuda --input <directory of PGM frames> --output <directory>"
                              "\n                     [--variant R|S|F1|F2|F3] [--sigma 1]"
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

void write_masks(const Options& options) {
    const auto frames = list_frames(options.input);
    if (frames.empty()) throw std::runtime_error(options.input.string() + " contains no PGM frames");
    // Masks are PGM files too, so in the input directory they would be read as frames next time.
    if (fs::exists(options.output) && fs::equivalent(options.output, options.input))
        throw usage_error("--output must not be the input directory");
    fs::create_directories(options.output);

    const Image<uint8_t> first = read_pgm(frames.front());
    const int W = first.width, H = first.height;
    const Job job = make_job(options.params, W, H, options.variant);
    Slot slot;
    try {
        create_slot(slot, std::size_t(W) * H);
        for (std::size_t i = 0; i < frames.size(); ++i) {
            const Image<uint8_t> in = i == 0 ? first : read_pgm(frames[i]);
            if (in.width != W || in.height != H)
                throw std::runtime_error(frames[i].string() + " differs in size from the first frame");
            std::memcpy(slot.hostIn, in.pixels.data(), in.pixels.size());
            enqueue_frame(job, slot);
            check(cudaEventSynchronize(slot.done));
            write_pgm(options.output / mask_name(i), ImageView<const uint8_t>{slot.hostOut, W, H, W});
        }
    } catch (...) {
        free_slot(slot);
        throw;
    }
    free_slot(slot);
    std::cout << "wrote " << frames.size() << " masks to " << options.output.string() << " (variant "
              << variant_name(options.variant) << ", sigma " << options.sigma << ", radius "
              << options.params.radius << ", threshold " << options.params.threshold << ")\n";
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
