#include "pipeline/measure.hpp"

#include <cmath>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <memory>
#include <stdexcept>

#include "pipeline/frame_source.hpp"
#include "pipeline/pgm.hpp"
#include "pipeline/pipeline.hpp"

namespace {

// The whole text must be a number; std::stod alone would accept "3x" as 3.
double to_number(const std::string& name, const std::string& text) {
    std::size_t used = 0;
    double value = 0;
    try {
        value = std::stod(text, &used);
    } catch (const std::logic_error&) {
        used = 0;
    }
    if (used == 0 || used != text.size() || !std::isfinite(value))
        throw std::invalid_argument("invalid " + name + ": " + text);
    return value;
}

int64_t to_count(const std::string& name, const std::string& text) {
    const double value = to_number(name, text);
    if (value < 0 || value != std::floor(value) || value > 1e9)
        throw std::invalid_argument(name + " must be a whole number in 0..1000000000");
    return static_cast<int64_t>(value);
}

} // namespace

bool parse_measure_option(const std::string& name, const std::string& value, MeasureOptions& m) {
    if (name == "--csv") {
        m.csv = value;
    } else if (name == "--hz") {
        m.hz = to_number(name, value);
        if (m.hz < 0)
            throw std::invalid_argument("--hz must not be negative");
    } else if (name == "--frames") {
        m.frames = to_count(name, value);
    } else if (name == "--warmup") {
        m.warmup = to_count(name, value);
    } else if (name == "--reference") {
        m.reference = value;
    } else if (name == "--run-id") {
        if (value.empty() || value.find_first_of(",\n") != std::string::npos)
            throw std::invalid_argument(
                "--run-id must be non-empty and contain no comma or newline");
        m.run_id = value;
    } else {
        return false;
    }
    return true;
}

Clock::time_point planned_time(Clock::time_point t0, int64_t index, double hz) {
    if (hz <= 0)
        return t0;
    const std::chrono::duration<double> offset(double(index) / hz);
    return t0 + std::chrono::duration_cast<Clock::duration>(offset);
}

void append_csv(const MeasureOptions& m, const RunInfo& run,
                const std::vector<FrameRecord>& records) {
    const bool is_new = !std::filesystem::exists(m.csv) || std::filesystem::file_size(m.csv) == 0;
    std::ofstream out(m.csv, std::ios::app);
    out << std::setprecision(9); // keeps 0.1 µs in times of long runs
    if (is_new)
        out << "run_id,frame_id,warmup,engine,variant,tile,width,height,sigma,radius,threshold,"
               "workers,hz,"
               "available_ms,ready_ms,latency_ms,wait_ms,compute_ms,gpu_ms,diff_pixels,dropped\n";
    for (const FrameRecord& r : records) {
        out << m.run_id << ',' << r.frame_id << ',' << (r.warmup ? 1 : 0) << ',' << run.engine
            << ',' << run.variant << ',' << run.tile << ',' << run.width << ',' << run.height << ','
            << run.sigma << ',' << run.radius << ',' << run.threshold << ',' << run.workers << ','
            << m.hz << ',' << r.available_ms << ',' << r.ready_ms << ','
            << r.ready_ms - r.available_ms << ',' << r.wait_ms << ',' << r.compute_ms << ',';
        if (r.gpu_ms >= 0)
            out << r.gpu_ms;
        out << ',' << r.diff_pixels << ",0\n";
    }
    out.flush();
    if (!out)
        throw std::runtime_error("cannot write " + m.csv.string());
}

std::vector<Image<uint8_t>> load_frames(const std::filesystem::path& input) {
    const std::unique_ptr<FrameSource> source = open_source(input);
    std::vector<Image<uint8_t>> frames;
    Image<uint8_t> gray;
    while (source->next(gray, nullptr)) {
        if (!frames.empty() &&
            (gray.width != frames.front().width || gray.height != frames.front().height))
            throw std::runtime_error("frame " + std::to_string(frames.size()) + " of " +
                                     input.string() + " differs in size from the first frame");
        frames.push_back(gray);
    }
    if (frames.empty())
        throw std::runtime_error(input.string() + " contains no frames");
    return frames;
}

std::vector<Image<uint8_t>> reference_masks(const Params& p,
                                            const std::vector<Image<uint8_t>>& frames,
                                            const std::filesystem::path& directory) {
    if (!directory.empty()) {
        std::vector<Image<uint8_t>> masks;
        for (std::size_t i = 0; i < frames.size(); ++i) {
            masks.push_back(read_pgm(directory / mask_name(i)));
            if (masks.back().width != frames[i].width || masks.back().height != frames[i].height)
                throw std::runtime_error("the reference mask " + mask_name(i) +
                                         " differs in size from its frame");
        }
        return masks;
    }
    Workspace ws(frames.front().width, frames.front().height);
    std::vector<Image<uint8_t>> masks;
    for (const Image<uint8_t>& frame : frames) {
        masks.emplace_back(frame.width, frame.height);
        process_frame_seq(p, frame.view(), masks.back().view(), ws);
    }
    return masks;
}

void check_reference(const std::filesystem::path& directory, std::size_t count) {
    if (directory.empty())
        return;
    for (std::size_t i = 0; i < count; ++i)
        if (!std::filesystem::exists(directory / mask_name(i)))
            throw std::runtime_error("the reference directory " + directory.string() + " has no " +
                                     mask_name(i));
}

int64_t count_differences(ImageView<const uint8_t> a, ImageView<const uint8_t> b) {
    int64_t count = 0;
    for (int y = 0; y < a.height; ++y)
        for (int x = 0; x < a.width; ++x)
            count += a.at(x, y) != b.at(x, y);
    return count;
}
