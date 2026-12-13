#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "pipeline/image.hpp"
#include "pipeline/params.hpp"

// Measurement mode shared by all programs, so that one script can run every engine the same way.
// The frames lie in RAM before the clock starts; for every frame the program records when it
// became available, when its mask was ready and how long the computation itself took.

using Clock = std::chrono::steady_clock;

inline double ms_between(Clock::time_point from, Clock::time_point to) {
    return std::chrono::duration<double, std::milli>(to - from).count();
}

struct MeasureOptions {
    std::filesystem::path csv; // empty: the program runs without measurement
    double hz = 0;             // camera emulation: frame i is available at t0 + i / hz; 0 = at once
    int64_t frames = 0; // measured frames, cycling through the input; 0 = every input frame once
    int64_t warmup = 0; // frames run first and marked in the CSV, so the analysis can skip them
    std::string run_id = "run";
    std::filesystem::path reference; // masks of the reference engine; empty: computed after the run
};

// Reads one measurement option into `m`. Returns false for an option it does not know and throws
// std::invalid_argument for a wrong value.
bool parse_measure_option(const std::string& name, const std::string& value, MeasureOptions& m);

// Moment at which frame `index` becomes available: at once without camera emulation, otherwise on
// the camera's schedule, also when the program is late, so that waiting in the queue is counted.
Clock::time_point planned_time(Clock::time_point t0, int64_t index, double hz);

// One row of the CSV. Times are milliseconds from the start of the run; gpu_ms is the time between
// GPU events around the kernels, or negative when the engine has none. wait_ms is the time the
// frame spent in the queue, from becoming available until its processing started.
struct FrameRecord {
    int64_t frame_id = 0;
    bool warmup = false;
    double available_ms = 0;
    double wait_ms = 0;
    double ready_ms = 0;
    double compute_ms = 0;
    double gpu_ms = -1;
    int64_t diff_pixels = 0;
};

// What the rows of one run share.
struct RunInfo {
    std::string engine;
    std::string variant;
    std::string tile; // tile of the fused GPU kernels, e.g. 32x16; empty for other engines
    int width = 0;
    int height = 0;
    std::string sigma;
    int radius = 0;
    uint32_t threshold = 0;
    int workers = 1; // threads, processes or GPU slots
};

// Appends the rows of a run to the CSV file and writes the header first when the file is new.
// No frame is ever dropped, which the column `dropped` states for the analysis.
void append_csv(const MeasureOptions& m, const RunInfo& run,
                const std::vector<FrameRecord>& records);

// Every frame of a video file or PGM directory, decoded before the measurement. Throws when the
// frames differ in size.
std::vector<Image<uint8_t>> load_frames(const std::filesystem::path& input);

// Validation after the measurement: the masks of the sequential reference engine for every input
// frame, and the number of pixels in which another mask differs. On large frames the reference
// engine takes long, so the masks it saved earlier for the same frames and parameters can be read
// from `directory` (mask_000000.pgm and on) instead; they are computed when it is empty.
std::vector<Image<uint8_t>> reference_masks(const Params& p,
                                            const std::vector<Image<uint8_t>>& frames,
                                            const std::filesystem::path& directory);

// Throws before the measurement when `directory` is given but lacks the mask of one of the `count`
// input frames, so that a wrong directory does not waste a whole run.
void check_reference(const std::filesystem::path& directory, std::size_t count);
int64_t count_differences(ImageView<const uint8_t> a, ImageView<const uint8_t> b);
