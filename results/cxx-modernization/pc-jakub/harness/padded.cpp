#include "pipeline/frame_source.hpp"
#include "pipeline/pgm.hpp"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <vector>
// Scratch test caller. Each image has 17 sentinel bytes after every active row.
int main(int argc, char** argv) {
    if (argc != 3)
        return 2;
    namespace fs = std::filesystem;
    using clock = std::chrono::steady_clock;
    const auto files = list_frames(argv[1]);
    if (files.size() != 120)
        return 3;
    fs::path out(argv[2]);
    fs::create_directories(out);
    std::vector<Image<uint8_t>> padded;
    for (const auto& path : files) {
        const auto input = read_pgm(path);
        if (input.width != 1920 || input.height != 1080)
            return 4;
        padded.emplace_back(1937, 1080);
        auto& p = padded.back();
        std::fill(p.pixels.begin(), p.pixels.end(), 0xee);
        for (int y = 0; y < 1080; ++y)
            std::copy_n(input.view().row(y), 1920, p.view().row(y));
    }
    std::vector<double> available, ready;
    available.reserve(120);
    ready.reserve(120);
    const auto t0 = clock::now();
    for (std::size_t i = 0; i < files.size(); ++i) {
        const fs::path file = out / files[i].filename();
        const auto start = clock::now();
        write_pgm(file, {padded[i].pixels.data(), 1920, 1080, 1937});
        const auto end = clock::now();
        available.push_back(std::chrono::duration<double, std::milli>(start - t0).count());
        ready.push_back(std::chrono::duration<double, std::milli>(end - t0).count());
    }
    for (std::size_t i = 0; i < files.size(); ++i)
        std::printf("%zu,%d,%.9f,%.9f\n", i, int(i < 20), available[i], ready[i]);
}
