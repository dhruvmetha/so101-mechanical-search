#pragma once

#include <immintrin.h>
#include <mujoco/mujoco.h>

namespace shelf {
// Four moving geoms against one obstacle. Only a strict separation suppresses
// the narrow phase. The caller supplies a conservative contact margin.
inline unsigned nearby_four(const mjModel *m, const mjData *d, const int *arm,
                            int obstacle, double margin) noexcept {
    const auto ids = _mm_loadu_si128(reinterpret_cast<const __m128i *>(arm));
    const auto xyz = _mm_mullo_epi32(ids, _mm_set1_epi32(3));
    const auto gather = [](const double *a, __m128i index) {
        const auto all = _mm256_castsi256_pd(_mm256_set1_epi64x(-1));
        return _mm256_mask_i32gather_pd(_mm256_setzero_pd(), a, index, all, sizeof(double));
    };
    const auto radius = gather(m->geom_rbound, ids) +
                        _mm256_set1_pd(m->geom_rbound[obstacle] + margin + 2e-5);
    auto distance2 = _mm256_setzero_pd();
    for (int i = 0; i < 3; ++i) {
        const auto delta = gather(d->geom_xpos + i, xyz) -
                           _mm256_set1_pd(d->geom_xpos[3 * obstacle + i]);
        distance2 += delta * delta;
    }
    return static_cast<unsigned>(_mm256_movemask_pd(
        _mm256_cmp_pd(distance2, radius * radius, _CMP_NGT_UQ)));
}

// Guaranteed clearance only. Planes and unknown contact models must fall back.
inline bool separated(const mjModel *m, const mjData *d, const int *arm, int n,
                      int obstacle, double margin) noexcept {
    int i = 0;
    for (; i + 4 <= n; i += 4)
        if (nearby_four(m, d, arm + i, obstacle, margin))
            return false;
    for (; i < n; ++i) {
        const double r = m->geom_rbound[arm[i]] + m->geom_rbound[obstacle] + margin + 2e-5;
        double delta[3];
        mju_sub3(delta, d->geom_xpos + 3 * arm[i], d->geom_xpos + 3 * obstacle);
        if (!(mju_dot3(delta, delta) > r * r))
            return false;
    }
    return true;
}
} // namespace shelf
