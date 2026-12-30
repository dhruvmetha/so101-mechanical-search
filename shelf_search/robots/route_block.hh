#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
namespace shelf::routes {
// Preserve VAMP sample order, stopping on the first invalid configuration.
// J includes the fixed gripper joints. N is the number planned by VAMP.
template <std::size_t R, std::size_t N, std::size_t J, class Scene, class Data>
bool validate_block(Scene *scene, const Data &data) {
    static_assert(J >= N && J <= 13);
    static_assert(R % 4 == 0);
    if (scene->mismatch)
        return false;
    std::array<float, N> q;
    for (size_t i = 0; i < R; i += 4) {
        unsigned mask = 0;
        if (scene->kernel) {
            double rows[4][13]{};
            for (size_t l = 0; l < 4; ++l) {
                for (size_t j = 0; j < N; ++j)
                    rows[l][j] = data[j * R + i + l];
                std::copy_n(scene->d->qpos + N, J - N, rows[l] + N);
            }
            mask = scene->kernel->clear(rows);
        }
        for (size_t l = 0; l < 4; ++l) {
            const bool clear = mask & (1u << l);
            if (clear && !scene->audit) {
                ++scene->checks;
                continue;
            }
            for (size_t j = 0; j < N; ++j)
                q[j] = data[j * R + i + l];
            if (!scene->valid(q.data())) {
                scene->mismatch = clear;
                return false;
            }
        }
    }
    return true;
}
} // namespace shelf::routes
