#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>

#include "pipeline/image.hpp"

// Frames per second as a fraction, e.g. 30000/1001 for NTSC video, which no double holds exactly.
struct FrameRate {
    int num;
    int den;
};

// A sequence of frames. It hides whether the frames come from a video file or from a directory
// of PGM images, so the rest of the program handles both in the same way.
class FrameSource {
public:
    virtual ~FrameSource() = default;

    // Returns false when there are no more frames. `rgb` may be null; it is filled only when
    // the caller needs the color picture, which is the case when the overlay is produced.
    virtual bool next(Image<uint8_t>& gray, RgbImage* rgb) = 0;

    // Tempo of the frames, which the video encoder of the overlay needs.
    virtual FrameRate fps() const = 0;
};

// Opens a directory of PGM frames or a video file, depending on what `input` points to.
std::unique_ptr<FrameSource> open_source(const std::filesystem::path& input);
