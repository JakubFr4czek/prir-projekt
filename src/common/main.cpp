#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>

#include "pipeline/frame_source.hpp"
#include "pipeline/pgm.hpp"
#include "pipeline/pipeline.hpp"
#ifdef PIPELINE_HAVE_VIDEO
#include "video.hpp"
#endif

namespace {

// Without --radius the radius follows from sigma as ceil(3σ), which covers almost the whole
// Gaussian bell.
struct Options {
    std::filesystem::path input;
    std::filesystem::path dump_frames;
    std::filesystem::path output;
    std::filesystem::path dump_stages;
    std::filesystem::path overlay;
    std::string engine = "seq";
    double sigma = 1.0;
    std::optional<int> radius;
    uint32_t threshold = 100;
};

std::runtime_error usage_error(const std::string& problem) {
    return std::runtime_error(
        problem +
        "\nusage: pipeline --input <video file or directory of PGM frames> --dump-frames <directory>"
        "\n       pipeline --input <...> --output <directory> [--engine seq|omp] [--sigma 1]"
        "\n                [--radius ceil(3*sigma)] [--threshold 100] [--dump-stages <directory>]"
        "\n                [--overlay <video file>]");
}

// std::stod and std::stoul accept trailing garbage such as "3x", so the whole value is checked.
double parse_double(const std::string& name, const std::string& value) {
    std::size_t used = 0;
    double result = 0;
    try {
        result = std::stod(value, &used);
    } catch (const std::exception&) {
        used = 0;
    }
    if (used == 0 || used != value.size() || !std::isfinite(result))
        throw usage_error("invalid value of " + name + ": " + value);
    return result;
}

long parse_integer(const std::string& name, const std::string& value) {
    std::size_t used = 0;
    long result = 0;
    try {
        result = std::stol(value, &used);
    } catch (const std::exception&) {
        used = 0;
    }
    if (used == 0 || used != value.size()) throw usage_error("invalid value of " + name + ": " + value);
    return result;
}

// The engines this build contains, by their name in --engine.
EngineFn find_engine(const std::string& name) {
    if (name == "seq") return process_frame_seq;
#ifdef PIPELINE_HAVE_OPENMP
    if (name == "omp") return process_frame_omp;
    throw usage_error("unknown engine " + name + " (available: seq, omp)");
#else
    throw usage_error("unknown engine " + name + " (available: seq; omp needs PIPELINE_WITH_OPENMP=ON)");
#endif
}

// Every option is followed by exactly one value.
Options parse_options(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; i += 2) {
        const std::string name = argv[i];
        if (i + 1 == argc) throw usage_error("missing value for " + name);
        const std::string value = argv[i + 1];
        if (name == "--input") {
            options.input = value;
        } else if (name == "--dump-frames") {
            options.dump_frames = value;
        } else if (name == "--output") {
            options.output = value;
        } else if (name == "--dump-stages") {
            options.dump_stages = value;
        } else if (name == "--overlay") {
#ifdef PIPELINE_HAVE_VIDEO
            options.overlay = value;
#else
            throw usage_error("--overlay needs a build with PIPELINE_WITH_VIDEO=ON");
#endif
        } else if (name == "--engine") {
            options.engine = value;
        } else if (name == "--sigma") {
            options.sigma = parse_double(name, value);
        } else if (name == "--radius") {
            const long radius = parse_integer(name, value);
            if (radius < 0 || radius > kMaxRadius) throw usage_error("--radius must be in 0..15");
            options.radius = static_cast<int>(radius);
        } else if (name == "--threshold") {
            const long threshold = parse_integer(name, value);
            if (threshold < 0 || threshold > 65535) throw usage_error("--threshold must be in 0..65535");
            options.threshold = static_cast<uint32_t>(threshold);
        } else {
            throw usage_error("unknown option " + name);
        }
    }
    if (options.input.empty()) throw usage_error("--input is required");
    if (options.dump_frames.empty() == options.output.empty())
        throw usage_error("exactly one of --dump-frames and --output is required");
    if (!options.overlay.empty() && options.output.empty()) throw usage_error("--overlay needs --output");
    find_engine(options.engine);
    return options;
}

// The number is zero-padded so that sorting the file names gives the order of the frames.
std::string numbered_name(const char* prefix, std::size_t index, const char* extension) {
    char name[64];
    std::snprintf(name, sizeof(name), "%s_%06zu.%s", prefix, index, extension);
    return name;
}

// Saves every frame of the source as a PGM file. The engines are compared on such files, because
// they hold the same bytes on every run and several MPI processes can read them independently.
// A directory that already holds frames is refused, so that one data set never mixes two films.
void dump_frames(FrameSource& source, const std::filesystem::path& directory) {
    std::filesystem::create_directories(directory);
    if (!list_frames(directory).empty())
        throw std::runtime_error(directory.string() + " already contains PGM frames; remove them or choose "
                                                      "another directory");
    Image<uint8_t> gray;
    std::size_t count = 0;
    while (source.next(gray, nullptr))
        write_pgm(directory / numbered_name("frame", count++, "pgm"), gray.view());
    std::cout << "wrote " << count << " frames (" << gray.width << 'x' << gray.height << ") to "
              << directory.string() << '\n';
}

// gx and gy do not fit in 8 bits, so they are written as raw int16 values in the byte order of
// the machine, row by row, without a header. The width and height are those of the matching
// b_*.pgm file.
void write_int16(const std::filesystem::path& path, const Image<int16_t>& image) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(image.pixels.data()),
              static_cast<std::streamsize>(image.pixels.size() * sizeof(int16_t)));
    out.flush();
    if (!out) throw std::runtime_error("cannot write " + path.string());
}

// Diagnostic mode: equal masks can hide a difference in an earlier stage, for example a wrong
// rounding of B, so the blurred image and both derivatives are saved for every frame.
void dump_stages(const Workspace& ws, const std::filesystem::path& directory, std::size_t index) {
    const GrayIn B = ws.B.view();
    Image<int16_t> gx(B.width, B.height), gy(B.width, B.height);
    for (int y = 0; y < B.height; ++y) sobel_gradient_row(B, gx.view(), gy.view(), y);
    write_pgm(directory / numbered_name("b", index, "pgm"), B);
    write_int16(directory / numbered_name("gx", index, "i16"), gx);
    write_int16(directory / numbered_name("gy", index, "i16"), gy);
}

// Computes the edge mask of every frame with the chosen engine and saves it under mask_name.
// With --overlay the edges are also drawn on the color frames, which are encoded into a video.
void write_masks(FrameSource& source, const Options& options) {
    const int radius = options.radius ? *options.radius : static_cast<int>(std::ceil(3.0 * options.sigma));
    if (radius > kMaxRadius)
        throw usage_error("radius ceil(3*sigma) = " + std::to_string(radius) +
                          " is above 15; pass a smaller --radius");
    // Masks are PGM files too, so in the input directory they would be read as frames next time.
    if (std::filesystem::exists(options.output) && std::filesystem::equivalent(options.output, options.input))
        throw usage_error("--output must not be the input directory");
    const Params params = make_params(options.sigma, radius, options.threshold);
    const EngineFn engine = find_engine(options.engine);
    std::filesystem::create_directories(options.output);
    if (!options.dump_stages.empty()) std::filesystem::create_directories(options.dump_stages);

    Image<uint8_t> gray, mask;
    RgbImage rgb;
    RgbImage* const color = options.overlay.empty() ? nullptr : &rgb;
#ifdef PIPELINE_HAVE_VIDEO
    std::optional<VideoWriter> video;
#endif
    std::optional<Workspace> ws;
    std::size_t count = 0;
    while (source.next(gray, color)) {
        if (!ws || ws->B.width != gray.width || ws->B.height != gray.height) {
            ws.emplace(gray.width, gray.height);
            mask = Image<uint8_t>(gray.width, gray.height);
        }
        engine(params, gray.view(), mask.view(), *ws);
        write_pgm(options.output / mask_name(count), mask.view());
        if (!options.dump_stages.empty()) dump_stages(*ws, options.dump_stages, count);
#ifdef PIPELINE_HAVE_VIDEO
        if (color) {
            apply_overlay(rgb, mask.view());
            if (!video) video.emplace(options.overlay, rgb.width, rgb.height, source.fps());
            video->write(rgb);
        }
#endif
        ++count;
    }
#ifdef PIPELINE_HAVE_VIDEO
    if (video) video->finish();
#endif
    std::cout << "wrote " << count << " masks to " << options.output.string() << " (engine " << options.engine
              << ", sigma " << options.sigma << ", radius " << radius << ", threshold " << options.threshold
              << ")\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options options = parse_options(argc, argv);
        const std::unique_ptr<FrameSource> source = open_source(options.input);
        if (!options.dump_frames.empty())
            dump_frames(*source, options.dump_frames);
        else
            write_masks(*source, options);
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "pipeline: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
