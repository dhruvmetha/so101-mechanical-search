#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>

namespace shelf {
using std::size_t;

// Each path retains its original contacts for stationary grays. For a moved
// gray the first intersecting footprint disc suffices, even for new blockers.
inline void obstructions(size_t count, size_t n, const double *moves,
                         size_t size, const double *footprint,
                         const unsigned char *blocked, int *counts) {
    for (size_t i = 0; i < count; ++i, moves += 3 * n) {
        int total = 0;
        for (size_t j = 1; j < n; ++j) {
            const double *move = moves + j * 3;
            if (move[0] <= 0) {
                total += blocked[j];
                continue;
            }
            for (size_t k = 0; k < size; ++k) {
                const double *disc = footprint + k * 3;
                const double dx = move[1] - disc[0], dy = move[2] - disc[1];
                if (dx * dx + dy * dy <= disc[2] * disc[2]) {
                    ++total;
                    break;
                }
            }
        }
        counts[i] = total;
    }
}

// Propagate the maximum travel to each downstream disc in projection order.
// Equal projections cannot form an edge.
inline void propagate(size_t n, const double *pos, const double *along, size_t *order,
                      double ux, double uy, double contact, double *out) {
    const auto travel = [out](size_t j) -> double & { return out[3 * j]; };
    const double contact2 = std::pow(contact, 2.);
    std::sort(order, order + n, [&](size_t a, size_t b) { return along[a] < along[b]; });
    for (size_t i = 0; i < n; ++i) {
        const size_t j = order[i];
        const double t = travel(j);
        if (t <= 0)
            continue;
        const double x = pos[2 * j], y = pos[2 * j + 1];
        for (size_t k = 0; k < n; ++k) {
            const double ds = along[k] - along[j];
            if (ds <= 0)
                continue;
            const double lateral = std::abs((pos[2 * k] - x) * uy - (pos[2 * k + 1] - y) * ux);
            if (lateral >= contact)
                continue;
            const double gap = std::max(0., ds - std::pow(contact2 - std::pow(lateral, 2.), 0.5));
            if (t > gap)
                travel(k) = std::max(travel(k), t - gap);
        }
    }
}
} // namespace shelf
