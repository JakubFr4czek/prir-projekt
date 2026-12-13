#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "pipeline/image.hpp"

// PGM is the simplest lossless image format: a short text header ("P5", width, height, 255)
// followed by the raw gray8 bytes, row by row. Frames are kept in it so that every engine reads
// exactly the same bytes. Both functions throw std::runtime_error when they fail.
Image<uint8_t> read_pgm(const std::filesystem::path& path);
void write_pgm(const std::filesystem::path& path, ImageView<const uint8_t> image);

// Returns the .pgm files of a directory sorted by name, which is the order of the frames.
std::vector<std::filesystem::path> list_frames(const std::filesystem::path& directory);

// Name of a numbered file, e.g. frame_000042.pgm. The number is zero-padded, so sorting the names
// gives the order of the frames.
std::string numbered_name(const char* prefix, std::size_t index, const char* extension);

// Throws when `output` is the directory `input`. Masks are PGM files too, so written among the
// input frames they would be read as frames by the next run.
void require_separate_output(const std::filesystem::path& output,
                             const std::filesystem::path& input);

// Name of the mask of frame `index`, e.g. mask_000042.pgm. Every engine uses the same names, so
// that the masks of two engines can be compared file by file.
std::string mask_name(std::size_t index);
