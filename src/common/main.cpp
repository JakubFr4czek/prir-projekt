#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "pipeline/engines.hpp"
#include "pipeline/frame_source.hpp"
#include "pipeline/measure.hpp"
#include "pipeline/pgm.hpp"
#include "pipeline/pipeline.hpp"
#ifdef PIPELINE_HAVE_VIDEO
#include "video.hpp"
#endif

namespace {

struct Options {
    std::filesystem::path input;
    std::filesystem::path dump_frames;
    std::filesystem::path output;
    std::filesystem::path dump_stages;
    std::filesystem::path overlay;
    std::string engine = "seq";
    std::string variant = "S"; // only for the CUDA engine
    std::string sigma = "1";   // as given, for the summary line
    Params params;
    MeasureOptions measure;
};

std::runtime_error usage_error(const std::string& problem) {
    return std::runtime_error(
        problem +
        "\nusage: pipeline --input <video file or directory of PGM frames> --dump-frames "
        "<directory>"
        "\n       pipeline --input <...> --output <directory> [--engine seq|omp|cuda] [--variant S]"
        "\n                [--sigma 1] [--radius ceil(3*sigma)] [--threshold 100]"
        "\n                [--dump-stages <directory>] [--overlay <video file>]"
        "\n       pipeline --input <...> --csv <file> [--output <directory>] [--engine ...] "
        "[--sigma ...]"
        "\n                [--hz 0] [--frames <count>] [--warmup 0] [--run-id <name>]"
        "\n                [--reference <directory of reference masks>]");
}

// The engine of --engine and --variant; a wrong name is a usage error.
Engine engine_of(const Options& options) {
    try {
        return find_engine(options.engine, options.variant);
    } catch (const std::invalid_argument& error) {
        throw usage_error(error.what());
    }
}

// Every option is followed by exactly one value.
Options parse_options(int argc, char** argv) {
    Options options;
    std::optional<std::string> radius; // without it the radius is ceil(3σ)
    std::string threshold = "100";
    for (int i = 1; i < argc; i += 2) {
        const std::string name = argv[i];
        if (i + 1 == argc)
            throw usage_error("missing value for " + name);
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
            if (!known)
                throw usage_error("unknown option " + name);
        }
    }
    const bool measuring = !options.measure.csv.empty();
    const MeasureOptions& m = options.measure;
    if (!measuring && (m.hz > 0 || m.frames > 0 || m.warmup > 0 ||
                       m.run_id != MeasureOptions{}.run_id || !m.reference.empty()))
        throw usage_error(
            "--hz, --frames, --warmup, --run-id and --reference work only with --csv");
    if (options.input.empty())
        throw usage_error("--input is required");
    if (options.dump_frames.empty() == (options.output.empty() && !measuring))
        throw usage_error("exactly one of --dump-frames and --output (or --csv) is required");
    if (!options.overlay.empty() && (options.output.empty() || measuring))
        throw usage_error("--overlay needs --output and does not work with --csv");
    if (!options.dump_stages.empty() && (measuring || !options.dump_frames.empty()))
        throw usage_error("--dump-stages works only with --output, without --csv");
    // The GPU keeps its intermediate images in device memory, so there are no stages to save.
    if (!options.dump_stages.empty() && options.engine == "cuda")
        throw usage_error("--dump-stages does not work with --engine cuda");
    if (!options.output.empty()) {
        try {
            require_separate_output(options.output, options.input);
        } catch (const std::runtime_error& error) {
            throw usage_error(error.what());
        }
    }
    engine_of(options);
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
        throw std::runtime_error(directory.string() +
                                 " already contains PGM frames; remove them or choose "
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
    if (!out)
        throw std::runtime_error("cannot write " + path.string());
}

// Diagnostic mode: equal masks can hide a difference in an earlier stage, for example a wrong
// rounding of B, so the blurred image and both derivatives are saved for every frame.
void dump_stages(const Workspace& ws, const std::filesystem::path& directory, std::size_t index) {
    const GrayIn blurred = ws.blurred.view();
    Image<int16_t> gx(blurred.width, blurred.height), gy(blurred.width, blurred.height);
    for (int y = 0; y < blurred.height; ++y)
        sobel_gradient_row(blurred, gx.view(), gy.view(), y);
    write_pgm(directory / numbered_name("b", index, "pgm"), blurred);
    write_int16(directory / numbered_name("gx", index, "i16"), gx);
    write_int16(directory / numbered_name("gy", index, "i16"), gy);
}

// Computes the edge mask of every frame with the chosen engine and saves it under mask_name.
// With --overlay the edges are also drawn on the color frames, which are encoded into a video.
// The time of the whole pipeline runs from opening the source, given as `start`, until the last
// mask is written and the video file is closed. It is also split into phases, which shows how much
// of it the engine takes and how much the decoding and writing around it.
void write_masks(FrameSource& source, const Options& options, Clock::time_point start) {
    const Params& params = options.params;
    const Engine engine = engine_of(options);
    std::filesystem::create_directories(options.output);
    if (!options.dump_stages.empty())
        std::filesystem::create_directories(options.dump_stages);

    Image<uint8_t> gray, mask;
    RgbImage rgb;
    RgbImage* const color = options.overlay.empty() ? nullptr : &rgb;
#ifdef PIPELINE_HAVE_VIDEO
    std::optional<VideoWriter> video;
#endif
    std::optional<Workspace> ws;
    std::size_t count = 0;
    // Each lap adds the time since the previous one to a phase, in milliseconds.
    double decode = 0, compute = 0, masks = 0, overlay = 0;
    Clock::time_point mark = Clock::now();
    const auto lap = [&mark](double& phase) {
        const Clock::time_point now = Clock::now();
        phase += ms_between(mark, now);
        mark = now;
    };
    while (source.next(gray, color)) {
        lap(decode);
#ifdef PIPELINE_HAVE_VIDEO
        // The encoder is opened before the first mask is written, so that a frame size it refuses
        // stops the program before it has written anything.
        if (color && !video) {
            video.emplace(options.overlay, rgb.width, rgb.height, source.fps());
            lap(overlay);
        }
#endif
        if (!ws || ws->blurred.width != gray.width || ws->blurred.height != gray.height) {
            ws.emplace(gray.width, gray.height);
            mask = Image<uint8_t>(gray.width, gray.height);
        }
        engine(params, gray.view(), mask.view(), *ws);
        lap(compute);
        write_pgm(options.output / mask_name(count), mask.view());
        if (!options.dump_stages.empty())
            dump_stages(*ws, options.dump_stages, count);
        lap(masks);
#ifdef PIPELINE_HAVE_VIDEO
        if (color) {
            apply_overlay(rgb, mask.view());
            video->write(rgb);
        }
#endif
        lap(overlay);
        ++count;
    }
    lap(decode); // the last call of next, which drains the decoder
#ifdef PIPELINE_HAVE_VIDEO
    if (video)
        video->finish();
#endif
    lap(overlay);
    const double seconds = ms_between(start, Clock::now()) / 1000;
    // scripts/run_experiments.sh reads the numbers of the last two lines by their positions.
    std::cout << "wrote " << count << " masks to " << options.output.string() << " (engine "
              << options.engine << ", sigma " << options.sigma << ", radius " << params.radius
              << ", threshold " << params.threshold << ")\n"
              << "pipeline time " << seconds << " s, " << double(count) / seconds << " FPS\n"
              << "phase times decode " << decode / 1000 << " s, engine " << compute / 1000
              << " s, masks " << masks / 1000 << " s, overlay " << overlay / 1000 << " s\n";
}

// Measurement mode. The frames are decoded and the masks allocated before the clock starts. Each
// frame becomes available on the schedule of --hz, waits if the engine is still busy and is then
// computed; nothing is dropped. Validation against the reference engine, the CSV and the masks are
// written only after the last frame.
void measure(const Options& options) {
    const std::vector<Image<uint8_t>> frames = load_frames(options.input);
    check_reference(options.measure.reference, frames.size());
    const MeasureOptions& m = options.measure;
    const int width = frames.front().width, height = frames.front().height;
    const int64_t total = m.warmup + (m.frames > 0 ? m.frames : int64_t(frames.size()));
    const auto input_of = [&](int64_t i) -> const Image<uint8_t>& {
        return frames[std::size_t(i) % frames.size()];
    };
    const Engine engine = engine_of(options);
    Workspace ws(width, height);
    std::vector<Image<uint8_t>> masks(static_cast<std::size_t>(total),
                                      Image<uint8_t>(width, height));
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
        r.wait_ms = ms_between(available, begin);
        r.ready_ms = ms_between(t0, ready);
        r.compute_ms = ms_between(begin, ready);
    }

    const std::vector<Image<uint8_t>> reference =
        reference_masks(options.params, frames, m.reference);
    for (int64_t i = 0; i < total; ++i)
        records[std::size_t(i)].diff_pixels = count_differences(
            masks[std::size_t(i)].view(), reference[std::size_t(i) % frames.size()].view());
    // The CUDA engine of this program waits for every frame and times it on the host, unlike
    // pipeline_cuda, so its rows get their own name.
    const bool cuda = options.engine == "cuda";
    const RunInfo run{cuda ? "cuda-sync" : options.engine,
                      cuda ? options.variant : "",
                      "",
                      width,
                      height,
                      options.sigma,
                      options.params.radius,
                      options.params.threshold,
                      engine_workers(options.engine)};
    append_csv(m, run, records);
    if (!options.output.empty()) {
        std::filesystem::create_directories(options.output);
        for (int64_t i = m.warmup; i < total; ++i)
            write_pgm(options.output / mask_name(std::size_t(i - m.warmup)),
                      masks[std::size_t(i)].view());
    }
    std::cout << "measured " << total - m.warmup << " frames after " << m.warmup
              << " warm-up frames, rows in " << m.csv.string() << '\n';
}

} // namespace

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
