#include <cmath>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "pipeline/params.hpp"

namespace {

// std::stod and std::stol accept trailing garbage such as "3x", so the whole text is checked.
double to_double(const char* name, const std::string& text) {
    std::size_t used = 0;
    double value = 0;
    try {
        value = std::stod(text, &used);
    } catch (const std::logic_error&) {
        used = 0;
    }
    if (used == 0 || used != text.size() || !std::isfinite(value))
        throw std::invalid_argument(std::string("invalid ") + name + ": " + text);
    return value;
}

long to_integer(const char* name, const std::string& text) {
    std::size_t used = 0;
    long value = 0;
    try {
        value = std::stol(text, &used);
    } catch (const std::logic_error&) {
        used = 0;
    }
    if (used == 0 || used != text.size())
        throw std::invalid_argument(std::string("invalid ") + name + ": " + text);
    return value;
}

} // namespace

Params parse_params(const std::string& sigma, const std::optional<std::string>& radius,
                    const std::string& threshold) {
    const double s = to_double("sigma", sigma);
    if (s < 0)
        throw std::invalid_argument("sigma " + sigma + " is negative");
    // Checked before the conversion to long, which a huge sigma would overflow.
    if (!radius && 3.0 * s > kMaxRadius)
        throw std::invalid_argument("sigma " + sigma +
                                    " needs radius ceil(3*sigma) above 15; give a smaller radius");
    const long r = radius ? to_integer("radius", *radius) : static_cast<long>(std::ceil(3.0 * s));
    if (r < 0 || r > kMaxRadius)
        throw std::invalid_argument("radius " + std::to_string(r) + " outside 0..15");
    const long t = to_integer("threshold", threshold);
    if (t < 0 || t > 65535)
        throw std::invalid_argument("threshold " + threshold + " outside 0..65535");
    return make_params(s, static_cast<int>(r), static_cast<uint32_t>(t));
}

Params make_params(double sigma, int radius, uint32_t threshold) {
    if (radius < 0 || radius > kMaxRadius)
        throw std::invalid_argument("radius outside 0..15");
    if (threshold > 65535)
        throw std::invalid_argument("threshold outside 0..65535");

    Params p;
    p.radius = radius;
    p.threshold = threshold;

    const int r = radius;
    if (r == 0) { // identity filter: diagnostic mode without blur
        p.q[0] = 256;
        return p;
    }
    // A sigma so small that 2·sigma² underflows to 0 would divide 0 by 0 below.
    if (!(2.0 * sigma * sigma > 0))
        throw std::invalid_argument("sigma must be > 0 and not vanishingly small");

    // Gaussian bell exp(-i² / (2σ²)) for i = -r..r, normalized below by its sum.
    std::vector<double> g(2 * r + 1);
    double total = 0.0;
    for (int i = -r; i <= r; ++i) {
        g[i + r] = std::exp(-double(i * i) / (2.0 * sigma * sigma));
        total += g[i + r];
    }

    // Scales the weights to integers that sum to 256, going from the outermost weight to the
    // centre and carrying each rounding error to the next weight. The sum of 256 keeps an image
    // of constant brightness unchanged.
    double err = 0.0;
    uint32_t side_sum = 0;
    for (int i = 0; i < r; ++i) {
        const double a = 256.0 * g[i] / total + err;
        const double v = std::floor(a + 0.5); // halves round up
        err = a - v;
        p.q[i] = p.q[2 * r - i] = static_cast<uint32_t>(v);
        side_sum += static_cast<uint32_t>(v);
    }
    p.q[r] = 256 - 2 * side_sum; // the centre completes the sum to 256
    return p;
}
