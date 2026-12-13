#pragma once

#include <optional>
#include <string>

#include "pipeline/pipeline.hpp"

// How the GPU engine handles the buffers between the stages. R (round trip) sends every
// intermediate result to the host and back, S (stay) keeps them on the GPU in four kernels.
// F1, F2 and F3 fuse more and more stages into one kernel: Sobel with the threshold, then also the
// vertical blur, then the whole pipeline.
enum class Variant { R, S, F1, F2, F3 };

inline const char* variant_name(Variant v) {
    switch (v) {
        case Variant::R:
            return "R";
        case Variant::S:
            return "S";
        case Variant::F1:
            return "F1";
        case Variant::F2:
            return "F2";
        case Variant::F3:
            return "F3";
    }
    return "?";
}

inline std::optional<Variant> parse_variant(const std::string& name) {
    for (Variant v : {Variant::R, Variant::S, Variant::F1, Variant::F2, Variant::F3})
        if (name == variant_name(v))
            return v;
    return std::nullopt;
}

// Tile of F2 and F3 in pixels. Its block of (w+2)×(h+2) threads must fit the limit of 1024 threads,
// and the size sets the shared-memory arrays of the kernels, so only the sizes compiled into
// kTiles can be chosen; the first one is the default.
struct TileSize {
    int width;
    int height;
};
inline constexpr TileSize kTiles[] = {{32, 16}, {16, 16}, {32, 8}, {64, 8}};

inline std::string tile_name(TileSize t) {
    return std::to_string(t.width) + "x" + std::to_string(t.height);
}

inline std::optional<TileSize> parse_tile(const std::string& name) {
    for (TileSize t : kTiles)
        if (name == tile_name(t))
            return t;
    return std::nullopt;
}

// Computes one frame on the GPU and returns when the mask is ready. It is a plain C++ declaration,
// so the tests can call the engine without knowing CUDA syntax.
void process_frame_cuda(Variant v, const Params& p, GrayIn in, GrayOut mask,
                        TileSize tile = kTiles[0]);
