#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "pipeline/frame_source.hpp"
#include "pipeline/measure.hpp"
#include "pipeline/pgm.hpp"
#include "pipeline/pipeline.hpp"
#ifdef PIPELINE_HAVE_VIDEO
#include "video.hpp"
#endif
#ifdef PIPELINE_HAVE_OPENMP
#include <omp.h>
#endif
#ifdef PIPELINE_HAVE_CUDA
#include "pipeline/engine_cuda.hpp"
#endif

namespace {

struct Options {
    std::filesystem::path input;
    std::filesystem::path dump_frames;
    std::filesystem::path output;
    std::filesystem::path dump_stages;
    std::filesystem::path overlay;
    std::string engine = "seq";
    std::string variant = "S";  // only for the CUDA engine
    std::string sigma = "1";    // as given, for the summary line
    Params params;
    MeasureOptions measure;
};

std::runtime_error usage_error(const std::string& problem) {
    return std::runtime_error(
        problem +
        "\nusage: pipeline --input <video file or directory of PGM frames> --dump-frames <directory>"
        "\n       pipeline --input <...> --output <directory> [--engine seq|omp|cuda] [--variant S]"
        "\n                [--sigma 1] [--radius ceil(3*sigma)] [--threshold 100]"
        "\n                [--dump-stages <directory>] [--overlay <video file>]"
        "\n       pipeline --input <...> --csv <file> [--output <directory>] [--engine ...] [--sigma ...]"
        "\n                [--hz 0] [--frames <count>] [--warmup 0] [--run-id <name>]");
}

// An engine computes the mask of one frame. A plain function pointer is not enough here, because
// the CUDA engine also needs its variant.
using Engine = std::function<void(const Params&, GrayIn, GrayOut, Workspace&)>;

// The engines this build contains, by their name in --engine; omp and cuda need their build options.
Engine find_engine(const std::string& name, const std::string& variant) {
    if (name == "seq") return process_frame_seq;
#ifdef PIPELINE_HAVE_OPENMP
    if (name == "omp") return process_frame_omp;
#endif
#ifdef PIPELINE_HAVE_CUDA
    if (name == "cuda") {
        const std::optional<Variant> v = parse_variant(variant);
        if (!v) throw usage_error("unknown variant " + variant + " (available: R, S, F1, F2, F3)");
        return [v = *v](const Params& p, GrayIn in, GrayOut mask, Workspace&) {
            process_frame_cuda(v, p, in, mask);
        };
    }
#endif
    throw usage_error("unknown engine " + name + " in this build (seq always; omp and cuda need "
                                                 "PIPELINE_WITH_OPENMP and PIPELINE_WITH_CUDA)");
}

// Threads, processes or GPU slots the engine uses, for the CSV.
int engine_workers(const std::string& name) {
#ifdef PIPELINE_HAVE_OPENMP
    if (name == "omp") return omp_get_max_threads();
#endif
    return 1;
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
        } else if (name == "--variant") {
            options.variant = value;
        } else if (name == "--sigma") {
            options.sigma = value;
        } else if (name == "--radius") {
            radius = value;
        } else if (name == "--threshold") {
            threshold = value;
        } else {
            bool known = false;
            try {
                known = parse_measure_option(name, value, options.measure);
            } catch (const std::invalid_argument& error) {
                throw usage_error(error.what());
            }
            if (!known) throw usage_error("unknown option " + name);
        }
    }
    const bool measuring = !options.measure.csv.empty();
    const MeasureOptions& m = options.measure;
    if (!measuring && (m.hz > 0 || m.frames > 0 || m.warmup > 0 || m.run_id != MeasureOptions{}.run_id))
        throw usage_error("--hz, --frames, --warmup and --run-id work only with --csv");
    if (options.input.empty()) throw usage_error("--input is required");
    if (options.dump_frames.empty() == (options.output.empty() && !measuring))
        throw usage_error("exactly one of --dump-frames and --output (or --csv) is required");
    if (!options.overlay.empty() && (options.output.empty() || measuring))
        throw usage_error("--overlay needs --output and does not work with --csv");
    if (!options.dump_stages.empty() && measuring)
        throw usage_error("--dump-stages does not work with --csv");
    find_engine(options.engine, options.variant);
    try {
        options.params = parse_params(options.sigma, radius, threshold);
    } catch (const std::invalid_argument& error) {
        throw usage_error(error.what());
    }
    return options;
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
// The time of the whole pipeline runs from opening the source, given as `start`, until the last
// mask is written and the video file is closed.
void write_masks(FrameSource& source, const Options& options, Clock::time_point start) {
    // Masks are PGM files too, so in the input directory they would be read as frames next time.
    if (std::filesystem::exists(options.output) && std::filesystem::equivalent(options.output, options.input))
        throw usage_error("--output must not be the input directory");
    const Params& params = options.params;
    const Engine engine = find_engine(options.engine, options.variant);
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
    const double seconds = ms_between(start, Clock::now()) / 1000;
    std::cout << "wrote " << count << " masks to " << options.output.string() << " (engine " << options.engine
              << ", sigma " << options.sigma << ", radius " << params.radius << ", threshold "
              << params.threshold << ")\n"
              << "pipeline time " << seconds << " s, " << double(count) / seconds << " FPS\n";
}

// Measurement mode. The frames are decoded and the masks allocated before the clock starts. Each
// frame becomes available on the schedule of --hz, waits if the engine is still busy and is then
// computed; nothing is dropped. Validation against the reference engine, the CSV and the masks are
// written only after the last frame.
void measure(const Options& options) {
    const std::vector<Image<uint8_t>> frames = load_frames(options.input);
    const MeasureOptions& m = options.measure;
    const int W = frames.front().width, H = frames.front().height;
    const int64_t total = m.warmup + (m.frames > 0 ? m.frames : int64_t(frames.size()));
    const auto input_of = [&](int64_t i) -> const Image<uint8_t>& {
        return frames[std::size_t(i) % frames.size()];
    };
    const Engine engine = find_engine(options.engine, options.variant);
    Workspace ws(W, H);
    std::vector<Image<uint8_t>> masks(static_cast<std::size_t>(total), Image<uint8_t>(W, H));
    std::vector<FrameRecord> records(static_cast<std::size_t>(total));

    const Clock::time_point t0 = Clock::now();
    for (int64_t i = 0; i < total; ++i) {
        const Clock::time_point planned = planned_time(t0, i, m.hz);
        std::this_thread::sleep_until(planned);
        const Clock::time_point available = m.hz > 0 ? planned : Clock::now();
        const Clock::time_point begin = Clock::now();
        engine(options.params, input_of(i).view(), masks[std::size_t(i)].view(), ws);
        const Clock::time_point ready = Clock::now();
        FrameRecord& r = records[std::size_t(i)];
        r.frame_id = i;
        r.warmup = i < m.warmup;
        r.available_ms = ms_between(t0, available);
        r.ready_ms = ms_between(t0, ready);
        r.compute_ms = ms_between(begin, ready);
    }

    const std::vector<Image<uint8_t>> reference = reference_masks(options.params, frames);
    for (int64_t i = 0; i < total; ++i)
        records[std::size_t(i)].diff_pixels =
            count_differences(masks[std::size_t(i)].view(), reference[std::size_t(i) % frames.size()].view());
    // The CUDA engine of this program waits for every frame and times it on the host, unlike
    // pipeline_cuda, so its rows get their own name.
    const bool cuda = options.engine == "cuda";
    const RunInfo run{cuda ? "cuda-sync" : options.engine, cuda ? options.variant : "", W, H, options.sigma,
                      options.params.radius, options.params.threshold, engine_workers(options.engine)};
    append_csv(m, run, records);
    if (!options.output.empty()) {
        std::filesystem::create_directories(options.output);
        for (int64_t i = m.warmup; i < total; ++i)
            write_pgm(options.output / mask_name(std::size_t(i - m.warmup)), masks[std::size_t(i)].view());
    }
    std::cout << "measured " << total - m.warmup << " frames after " << m.warmup
              << " warm-up frames, rows in " << m.csv.string() << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options options = parse_options(argc, argv);
        if (!options.measure.csv.empty()) {
            measure(options);
            return EXIT_SUCCESS;
        }
        const Clock::time_point start = Clock::now();
        const std::unique_ptr<FrameSource> source = open_source(options.input);
        if (!options.dump_frames.empty())
            dump_frames(*source, options.dump_frames);
        else
            write_masks(*source, options, start);
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "pipeline: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
