// GPU version of the program: computes the mask of every frame of a video file or PGM directory on
// the GPU and saves it under mask_name. It also measures every frame, like the measurement mode of
// `pipeline`, so that one script can run all engines the same way.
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
#include "pipeline/measure.hpp"
#include "pipeline/pgm.hpp"

namespace {

namespace fs = std::filesystem;

struct Options {
    fs::path input;
    fs::path output;
    Variant variant = Variant::S;
    TileSize tile = kTiles[0];
    int slots = 1;
    std::string sigma = "1"; // as given, for the summary line
    Params params;
    MeasureOptions measure;
};

std::runtime_error usage_error(const std::string& problem) {
    return std::runtime_error(
        problem + "\nusage: pipeline_cuda --input <video file or directory of PGM frames>"
                  "\n         [--output <directory>] [--csv <file>] [--variant R|S|F1|F2|F3]"
                  "\n         [--tile 32x16|16x16|32x8|64x8] [--slots 1]"
                  "\n         [--sigma 1] [--radius ceil(3*sigma)] [--threshold 100]"
                  "\n         [--hz 0] [--frames <count>] [--warmup 0] [--run-id <name>]"
                  "\n         [--reference <directory of reference masks>]");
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
        } else if (name == "--output") {
            options.output = value;
        } else if (name == "--variant") {
            const std::optional<Variant> v = parse_variant(value);
            if (!v)
                throw usage_error("unknown variant " + value + " (available: R, S, F1, F2, F3)");
            options.variant = *v;
        } else if (name == "--tile") {
            const std::optional<TileSize> t = parse_tile(value);
            if (!t)
                throw usage_error("unknown tile " + value +
                                  " (available: 32x16, 16x16, 32x8, 64x8)");
            options.tile = *t;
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
    if (options.input.empty() || (options.output.empty() && options.measure.csv.empty()))
        throw usage_error("--input and at least one of --output and --csv are required");
    try {
        if (!options.output.empty())
            require_separate_output(options.output, options.input);
    } catch (const std::runtime_error& error) {
        throw usage_error(error.what());
    }
    try {
        options.params = parse_params(options.sigma, radius, threshold);
    } catch (const std::invalid_argument& error) {
        throw usage_error(error.what());
    }
    return options;
}

// Several slots keep several frames in flight, each in its own stream, so that one frame can be
// copied while the kernels compute another; one slot means no overlap and serves as the reference.
// Frame j goes to slot j % slots, and its download is queued only after the upload of frame j + 1,
// because the copy engine runs the copies of all streams in the order they were queued (see
// enqueue_download). Queue policy: no frame is dropped; a frame waits until its slot is free.
// The frames are decoded and all buffers allocated before the clock starts; validation, the CSV
// and the masks are written after the last frame.
void run(const Options& options) {
    const std::vector<Image<uint8_t>> frames = load_frames(options.input);
    check_reference(options.measure.reference, frames.size());
    const MeasureOptions& m = options.measure;
    const int width = frames.front().width, height = frames.front().height;
    const std::size_t n = std::size_t(width) * height;
    const int64_t total = m.warmup + (m.frames > 0 ? m.frames : int64_t(frames.size()));
    const Job job = make_job(options.params, width, height, options.variant, options.tile);
    std::vector<Image<uint8_t>> masks(static_cast<std::size_t>(total),
                                      Image<uint8_t>(width, height));
    std::vector<FrameRecord> records(static_cast<std::size_t>(total));

    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0));
    std::cout << prop.name << ": copy engines = " << prop.asyncEngineCount << '\n';

    std::vector<Slot> slots(std::size_t(options.slots));
    Clock::time_point t0;
    // Takes the mask of a finished frame. The host notices the end of the frame here, which is the
    // moment its latency ends; the GPU events give the time of its kernels.
    const auto collect = [&](Slot& s) {
        FrameRecord& r = records[std::size_t(s.frame)];
        r.ready_ms = ms_between(t0, Clock::now());
        float gpu_ms = 0;
        check(cudaEventElapsedTime(&gpu_ms, s.kernels_begin, s.kernels_end));
        r.gpu_ms = r.compute_ms = gpu_ms;
        std::memcpy(masks[std::size_t(s.frame)].pixels.data(), s.host_mask, n);
        s.frame = -1;
        s.downloading = false;
    };
    // Collects every frame whose `done` event has passed.
    const auto poll = [&] {
        for (Slot& s : slots) {
            if (s.frame < 0 || !s.downloading)
                continue;
            const cudaError_t state = cudaEventQuery(s.done);
            if (state == cudaErrorNotReady)
                continue;
            check(state);
            collect(s);
        }
    };

    // A slot whose frame is computed or queued, but whose download is not queued yet.
    const auto awaits_download = [](const Slot* s) {
        return s && s->frame >= 0 && !s->downloading;
    };

    try {
        for (Slot& s : slots)
            create_slot(s, n);
        t0 = Clock::now();
        Slot* previous = nullptr;
        for (int64_t j = 0; j < total; ++j) {
            Slot& s = slots[std::size_t(j % options.slots)];
            // host_input is overwritten only after `done` confirmed the end of the slot's previous frame.
            if (s.frame >= 0 && !s.downloading)
                enqueue_download(job, s);
            while (s.frame >= 0)
                poll();
            const Clock::time_point planned = planned_time(t0, j, m.hz);
            // Waiting for the camera idles the GPU anyway, so the previous download need not wait.
            if (Clock::now() < planned && awaits_download(previous))
                enqueue_download(job, *previous);
            while (Clock::now() < planned)
                poll();

            std::memcpy(s.host_input, frames[std::size_t(j) % frames.size()].pixels.data(), n);
            FrameRecord& r = records[std::size_t(j)];
            r.frame_id = j;
            r.warmup = j < m.warmup;
            const Clock::time_point start = Clock::now();
            r.available_ms = ms_between(t0, m.hz > 0 ? planned : start);
            r.wait_ms = ms_between(m.hz > 0 ? planned : start, start);
            s.frame = int(j);
            enqueue_compute(job, s);
            // The previous frame's download is queued only now, behind this frame's upload.
            if (previous != &s && awaits_download(previous))
                enqueue_download(job, *previous);
            previous = &s;
        }
        for (Slot& s : slots)
            if (s.frame >= 0 && !s.downloading)
                enqueue_download(job, s);
        for (bool busy = true; busy;) {
            poll();
            busy =
                std::any_of(slots.begin(), slots.end(), [](const Slot& s) { return s.frame >= 0; });
        }
    } catch (...) {
        cudaDeviceSynchronize(); // other slots may still copy into their buffers
        for (Slot& s : slots)
            free_slot(s);
        throw;
    }
    for (Slot& s : slots)
        free_slot(s);

    const std::vector<Image<uint8_t>> reference =
        reference_masks(options.params, frames, m.reference);
    int64_t different = 0;
    double last_ready = 0;
    for (int64_t i = 0; i < total; ++i) {
        FrameRecord& r = records[std::size_t(i)];
        r.diff_pixels = count_differences(masks[std::size_t(i)].view(),
                                          reference[std::size_t(i) % frames.size()].view());
        different += i >= m.warmup && r.diff_pixels > 0; // the summary counts measured frames
        last_ready = std::max(last_ready, r.ready_ms);
    }
    // The tile matters only to the fused variants, so the other rows leave it empty.
    const bool tiled = options.variant == Variant::F2 || options.variant == Variant::F3;
    const std::string tile = tiled ? tile_name(options.tile) : "";
    if (!m.csv.empty())
        append_csv(m,
                   RunInfo{"cuda", variant_name(options.variant), tile, width, height,
                           options.sigma, options.params.radius, options.params.threshold,
                           options.slots},
                   records);
    if (!options.output.empty()) {
        fs::create_directories(options.output);
        for (int64_t i = m.warmup; i < total; ++i)
            write_pgm(options.output / mask_name(std::size_t(i - m.warmup)),
                      masks[std::size_t(i)].view());
    }

    const double seconds = (last_ready - records[std::size_t(m.warmup)].available_ms) / 1000;
    const int64_t measured = total - m.warmup;
    std::cout << measured << " frames after " << m.warmup << " warm-up frames (variant "
              << variant_name(options.variant) << (tiled ? ", tile " + tile : "") << ", slots "
              << options.slots << ", sigma " << options.sigma << ", radius "
              << options.params.radius << ", threshold " << options.params.threshold
              << "): " << seconds << " s, " << double(measured) / seconds << " FPS, " << different
              << " frames differ from the reference\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        run(parse_options(argc, argv));
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "pipeline_cuda: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
