// Study 25/32 geometric score and Aware contact propagation. Preserve product
// rounding and Python scalar powers (-ffp-contract=off -fno-builtin-pow).
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include "../../ranking.hh"

namespace {
using std::size_t;
struct Scene {
    double front, back, wall, radius, half, touch;
};

double score(const Scene &s, const double *pos, const unsigned char *blockers, size_t n,
             double length, double dy, const double *distances) {
    double value = -0.5 * length;
    const double ry = pos[1];
    for (size_t j = 0; j < n; ++j, distances += 3) {
        const double d = distances[0], t = distances[1];
        const double entry = std::max(0., 1 - distances[2] / s.touch);
        if (j == 0) {
            value -= 2 * entry + 2 * std::max(0., 1 - d / (s.touch + 0.005));
            continue;
        }
        value -= 0.35 * entry;
        const double contact = std::clamp((s.touch - d) / s.radius, 0., 1.);
        if (!blockers[j]) {
            value -= 0.25 * contact;
            continue;
        }
        const double len = std::max(length, 1e-10);
        const double shift = dy * std::clamp((len - t + s.radius) / len, 0., 1.);
        const double y = pos[2 * j + 1], before = std::abs(y - ry);
        const double after = std::abs(y + shift - ry);
        const double gain = std::min(1., (after - before) / std::max(s.radius, s.half - before));
        value += contact * (0.4 + gain + 0.5 * (after > s.half) -
                            0.8 * (std::abs(y + shift) > s.wall - s.radius));
    }
    return value;
}

// Contacts propagate strictly forward. Equal projections cannot form an edge.
int predict(const Scene &s, const double *pos, const double *pair, double length, size_t n,
            double *along, size_t *order, double *out) {
    const auto travel = [out](size_t j) -> double & { return out[3 * j]; };
    if (length < 1e-10) {
        std::fill_n(out, n * 3, 0.);
        return 0;
    }
    const double ux = (pair[2] - pair[0]) / length, uy = (pair[3] - pair[1]) / length;
    const double contact = 2 * s.radius;
    const double touch2 = std::pow(s.touch, 2.);
    int risk = 0;
    for (size_t j = 0; j < n; ++j) {
        const double x = pos[2 * j], y = pos[2 * j + 1];
        along[j] = x * ux + y * uy;
        travel(j) = 0;
        const double dx = x - pair[0], dy = y - pair[1];
        const double d = std::abs(dx * uy - dy * ux);
        if (d <= s.touch) {
            const double t = dx * ux + dy * uy;
            const double chord = std::pow(touch2 - d * d, 0.5);
            if (t + chord >= 0 && t - chord <= length) {
                travel(j) = length - std::max(0., t - chord);
                risk += j == 0;
            }
        }
    }
    shelf::propagate(n, pos, along, order, ux, uy, contact, out);
    for (size_t j = 0; j < n; ++j) {
        const double t = travel(j);
        const double x = pos[2 * j], y = pos[2 * j + 1];
        const double px = x + t * ux, py = y + t * uy;
        out[3 * j + 1] = px;
        out[3 * j + 2] = py;
        if (t <= 0)
            continue;
        risk += j == 0 || px < s.front + s.radius || px > s.back - s.radius ||
                std::abs(py) > s.wall - s.radius;
    }
    return risk;
}
} // namespace

extern "C" void iiwa_rank_v1(const Scene *scene, std::size_t n, const double *pos,
                             const unsigned char *blockers, std::size_t count, const double *pairs,
                             const double *lengths, const double *distances, bool aware,
                             double *base, int *risks, double *moves, double *along,
                             std::size_t *order) {
    std::iota(order, order + n, std::size_t{0});
    for (std::size_t i = 0; i < count; ++i, pairs += 4, distances += 3 * n) {
        base[i] = score(*scene, pos, blockers, n, lengths[i], pairs[3] - pairs[1], distances);
        if (aware)
            risks[i] = predict(*scene, pos, pairs, lengths[i], n, along, order, moves + i * n * 3);
    }
}

extern "C" void iiwa_obstructions_v1(std::size_t count, std::size_t n, const double *moves,
                                     std::size_t size, const double *footprint,
                                     const unsigned char *blocked, int *counts) {
    shelf::obstructions(count, n, moves, size, footprint, blocked, counts);
}
