// Live prototype: takes frames from a camera (or a video file played at its own tempo), computes the
// mask with the chosen engine and draws the edges on the picture in a window. Keys: + and - change
// the threshold, m toggles between the picture and the mask, q or Esc quits.
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "pipeline/engines.hpp"
#include "pipeline/measure.hpp"
#include "pipeline/pipeline.hpp"

namespace {

// A camera cannot be paused: when the engine is slower than the camera, a queue of frames would
// grow and the picture on screen would lag more and more. In AR a stale frame is worse than a
// skipped one, so this box keeps only the newest frame and counts the ones replaced unseen.
class LatestFrame {
public:
    void put(cv::Mat& frame, Clock::time_point captured) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (fresh_)
            ++dropped_;          // the previous frame was not taken in time
        cv::swap(frame, frame_); // buffers are exchanged, pixels are not copied
        captured_ = captured;
        fresh_ = true;
        ready_.notify_one();
    }

    // Waits for a frame newer than the last one taken; returns false when the source has ended.
    bool take(cv::Mat& out, Clock::time_point& captured) {
        std::unique_lock<std::mutex> lock(mutex_);
        ready_.wait(lock, [&] { return fresh_ || closed_; });
        if (!fresh_)
            return false;
        cv::swap(out, frame_);
        captured = captured_;
        fresh_ = false;
        return true;
    }

    void close() {
        std::lock_guard<std::mutex> lock(mutex_);
        closed_ = true;
        ready_.notify_all();
    }

    long dropped() {
        std::lock_guard<std::mutex> lock(mutex_);
        return dropped_;
    }

private:
    std::mutex mutex_;
    std::condition_variable ready_;
    cv::Mat frame_;
    Clock::time_point captured_;
    bool fresh_ = false;
    bool closed_ = false;
    long dropped_ = 0;
};

struct Options {
    std::optional<int> camera;
    std::string file;
    int width = 0; // resolution requested from the camera; 0 keeps its default
    int height = 0;
    std::string engine = "omp";
    std::string variant = "S";
    Params params;
};

std::runtime_error usage_error(const std::string& problem) {
    return std::runtime_error(
        problem + "\nusage: pipeline_live (--camera <number> | --file <video file>)"
                  "\n  [--width <px>] [--height <px>] [--engine seq|omp|cuda] [--variant S]"
                  "\n  [--sigma 1] [--radius ceil(3*sigma)] [--threshold 100]");
}

int to_int(const std::string& name, const std::string& value) {
    std::size_t used = 0;
    int result = 0;
    try {
        result = std::stoi(value, &used);
    } catch (const std::logic_error&) {
        used = 0;
    }
    if (used == 0 || used != value.size() || result < 0)
        throw usage_error("invalid value of " + name);
    return result;
}

// Every option is followed by exactly one value.
Options parse_options(int argc, char** argv) {
    Options options;
    std::string sigma = "1", threshold = "100";
    std::optional<std::string> radius; // without it the radius is ceil(3σ)
    for (int i = 1; i < argc; i += 2) {
        const std::string name = argv[i];
        if (i + 1 == argc)
            throw usage_error("missing value for " + name);
        const std::string value = argv[i + 1];
        if (name == "--camera") {
            options.camera = to_int(name, value);
        } else if (name == "--file") {
            options.file = value;
        } else if (name == "--width") {
            options.width = to_int(name, value);
        } else if (name == "--height") {
            options.height = to_int(name, value);
        } else if (name == "--engine") {
            options.engine = value;
        } else if (name == "--variant") {
            options.variant = value;
        } else if (name == "--sigma") {
            sigma = value;
        } else if (name == "--radius") {
            radius = value;
        } else if (name == "--threshold") {
            threshold = value;
        } else {
            throw usage_error("unknown option " + name);
        }
    }
    if (options.camera.has_value() == !options.file.empty())
        throw usage_error("exactly one of --camera and --file is required");
    try {
        options.params = parse_params(sigma, radius, threshold);
        find_engine(options.engine, options.variant);
    } catch (const std::invalid_argument& error) {
        throw usage_error(error.what());
    }
    return options;
}

std::string status_line(double fps, double latency_ms, long dropped, uint32_t threshold) {
    std::ostringstream text;
    text.setf(std::ios::fixed);
    text.precision(1);
    text << fps << " FPS  latency " << latency_ms << " ms  dropped " << dropped << "  T "
         << threshold;
    return text.str();
}

void run(Options options) {
    cv::VideoCapture capture;
    if (options.camera) {
#ifdef __linux__
        // On Linux OpenCV tries GStreamer first, which ignores the format asked for below, so the
        // camera is opened directly through V4L2.
        capture.open(*options.camera, cv::CAP_V4L2);
#elif defined(__APPLE__)
        // On macOS the FFmpeg backend opens the device but returns no frames, so use AVFoundation.
        capture.open(*options.camera, cv::CAP_AVFOUNDATION);
#else
        capture.open(*options.camera);
#endif
#ifndef __APPLE__
        // USB cameras usually offer raw YUYV and compressed MJPG. OpenCV asks for YUYV, which needs
        // several times more bandwidth, so at higher resolutions, or over a USB link forwarded into
        // WSL, it gives fewer frames or none at all. A camera without MJPG keeps its own format.
        capture.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));
#endif
        if (options.width > 0)
            capture.set(cv::CAP_PROP_FRAME_WIDTH, options.width);
        if (options.height > 0)
            capture.set(cv::CAP_PROP_FRAME_HEIGHT, options.height);
    } else {
        capture.open(options.file);
    }
    if (!capture.isOpened())
        throw std::runtime_error("cannot open the camera or the file");
    const Engine engine = find_engine(options.engine, options.variant);

    // The first call of an engine is slow: the CUDA engine creates its context and buffers then,
    // which takes a few hundred milliseconds. It is made on a blank frame of the reported size
    // before the first read, because a camera on Linux starts sending frames at the first read and
    // the frames sent during this call would be dropped.
    const int w = static_cast<int>(capture.get(cv::CAP_PROP_FRAME_WIDTH));
    const int h = static_cast<int>(capture.get(cv::CAP_PROP_FRAME_HEIGHT));
    if (w > 0 && h > 0) {
        const cv::Mat blank(h, w, CV_8UC1, cv::Scalar(0));
        cv::Mat out(h, w, CV_8UC1);
        Workspace warmup(w, h);
        engine(options.params, GrayIn{blank.data, w, h, static_cast<std::ptrdiff_t>(blank.step)},
               GrayOut{out.data, w, h, static_cast<std::ptrdiff_t>(out.step)}, warmup);
    }

    // The first frame is read before the camera thread starts, because a camera may deliver another
    // resolution than requested, and the buffers are allocated for the one it really gives.
    cv::Mat bgr;
    for (int attempt = 0; attempt < 50 && bgr.empty(); ++attempt) {
        if (!capture.read(bgr)) bgr.release();
        if (bgr.empty()) std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    if (bgr.empty())
        throw std::runtime_error("the source gave no frame");
    const int width = bgr.cols, height = bgr.rows;
    cv::Mat gray(height, width, CV_8UC1), mask(height, width, CV_8UC1);
    Workspace ws(width, height);
    const GrayOut mask_view{mask.data, width, height, static_cast<std::ptrdiff_t>(mask.step)};

    // A file is played at the tempo of the recording, so that it behaves like a camera.
    LatestFrame latest;
    latest.put(bgr, Clock::now());
    std::exception_ptr camera_error;
    const double file_fps = options.file.empty() ? 0 : capture.get(cv::CAP_PROP_FPS);
    std::jthread camera([&](std::stop_token stop) {
        try {
            const Clock::time_point start = Clock::now();
            cv::Mat frame;
            // Waiting on a condition variable with the stop token wakes up as soon as a stop is
            // requested, so a slow file does not delay the end of the program by a frame period.
            std::mutex pace_mutex;
            std::condition_variable_any pace;
            for (long i = 1; !stop.stop_requested(); ++i) {
                if (file_fps > 0) {
                    std::unique_lock lock(pace_mutex);
                    pace.wait_until(lock, stop, planned_time(start, i, file_fps),
                                    [] { return false; });
                    if (stop.stop_requested())
                        break;
                }
                // A file ends normally; a camera that stops delivering frames, e.g. one unplugged,
                // is an error, which must not look like a normal end of the program.
                if (!capture.read(frame) || frame.empty()) {
                    if (options.camera)
                        throw std::runtime_error("the camera stopped delivering frames");
                    break;
                }
                latest.put(frame, Clock::now());
            }
        } catch (...) {
            camera_error = std::current_exception(); // reported by the main thread after the join
        }
        latest.close();
    });

    // The window runs in the main thread, which macOS requires.
    bool show_mask = false;
    long shown = 0, in_second = 0;
    double fps = 0, worst_latency = 0;
    std::vector<double> latencies;
    Clock::time_point fps_start = Clock::now(), captured;
    while (latest.take(bgr, captured)) {
        if (bgr.cols != width || bgr.rows != height)
            throw std::runtime_error("the source changed its resolution");
        cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
        const GrayIn in{gray.data, width, height, static_cast<std::ptrdiff_t>(gray.step)};
        engine(options.params, in, mask_view, ws);
        const double latency = ms_between(captured, Clock::now());
        latencies.push_back(latency);
        worst_latency = std::max(worst_latency, latency);

        // FPS over the last half second.
        ++shown;
        ++in_second;
        const double elapsed = ms_between(fps_start, Clock::now());
        if (elapsed >= 500) {
            fps = 1000 * in_second / elapsed;
            in_second = 0;
            fps_start = Clock::now();
        }

        if (!show_mask)
            bgr.setTo(cv::Scalar(120, 255, 0), mask); // edge color RGB (0, 255, 120) as BGR
        cv::Mat& view = show_mask ? mask : bgr;
        // White text on a black box, so that it stays readable over the white edges of the mask.
        const std::string status =
            status_line(fps, latency, latest.dropped(), options.params.threshold);
        const cv::Point origin{16, 36};
        int baseline = 0;
        const cv::Size text = cv::getTextSize(status, cv::FONT_HERSHEY_SIMPLEX, 0.8, 2, &baseline);
        cv::rectangle(view, origin + cv::Point(-8, -text.height - 8),
                      origin + cv::Point(text.width + 8, baseline + 8), cv::Scalar::all(0),
                      cv::FILLED);
        cv::putText(view, status, origin, cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(255, 255, 255),
                    2);
        cv::imshow("pipeline_live", view);

        const int key = cv::waitKey(1) & 0xFF;
        if (key == 'q' || key == 27)
            break;
        if (cv::getWindowProperty("pipeline_live", cv::WND_PROP_VISIBLE) < 1)
            break; // closed by mouse
        if (key == 'm')
            show_mask = !show_mask;
        uint32_t& threshold = options.params.threshold;
        if (key == '+' || key == '=')
            threshold = std::min<uint32_t>(threshold + 10, 65535);
        if (key == '-')
            threshold -= std::min<uint32_t>(threshold, 10);
    }
    camera.request_stop();
    camera.join();
    cv::destroyAllWindows();
    if (camera_error)
        std::rethrow_exception(camera_error);

    std::sort(latencies.begin(), latencies.end());
    const double median = latencies.empty() ? 0 : latencies[latencies.size() / 2];
    std::cout << "shown " << shown << " frames, dropped " << latest.dropped() << ", latency median "
              << median << " ms, max " << worst_latency << " ms (engine " << options.engine << ", "
              << width << 'x' << height << ")\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        run(parse_options(argc, argv));
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "pipeline_live: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
