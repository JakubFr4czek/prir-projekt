#pragma once

#include <filesystem>
#include <memory>

#include "pipeline/frame_source.hpp"

// Opens a video file as a frame source that decodes it with the FFmpeg libraries, inside this process.
std::unique_ptr<FrameSource> open_video(const std::filesystem::path& file);

// Encodes RGB frames as H.264 into a video file whose container follows from the extension,
// e.g. .mp4. finish() must be called after the last frame; without it the file stays incomplete.
class VideoWriter {
public:
    VideoWriter(const std::filesystem::path& file, int width, int height, FrameRate fps);
    ~VideoWriter();

    void write(const RgbImage& frame);
    void finish();

private:
    struct Encoder;
    std::unique_ptr<Encoder> encoder_;
};
