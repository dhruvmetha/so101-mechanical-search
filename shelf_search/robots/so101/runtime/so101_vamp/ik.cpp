// One side-IK iteration on the private _SideWorkspace probe. Keep the
// column-major Jacobian and NumPy's exact matrix products and solve in Python.
#include <mujoco/mujoco.h>

#include <algorithm>
#include <cmath>
#include <limits>

namespace {
struct Workspace {
    const mjModel *m;
    mjData *d;
    int qpos[5], dof[5], site, tips[2];
    double low[5], high[5], q[5], dq[5], target[3], max_step;
    double *j0, *j1, *jacr, *jacobian, *error;
};
} // namespace

extern "C" int so101_side_v1(Workspace *work, int update, int final_pose) {
    auto &w = *work;
    const auto *m = w.m;
    auto *d = w.d;
    if (update) {
        double maximum = 1e-12;
        for (double step : w.dq)
            maximum = std::max(maximum, std::abs(step));
        const double scale = std::min(1.0, w.max_step / maximum);
        for (int j = 0; j < 5; ++j)
            w.q[j] = std::clamp(w.q[j] + w.dq[j] * scale, w.low[j], w.high[j]);
    }
    for (int j = 0; j < 5; ++j)
        d->qpos[w.qpos[j]] = w.q[j];
    mj_kinematics(m, d);
    if (final_pose)
        return 1;

    const auto *a = d->geom_xpos + 3 * w.tips[0];
    const auto *b = d->geom_xpos + 3 * w.tips[1];
    const auto *r = d->site_xmat + 9 * w.site;
    const double up[3] = {r[1], r[4], r[7]}, vertical[3] = {0, 0, 1};
    double rotation[3];
    mju_cross(rotation, up, vertical);
    auto *e = w.error;
    for (int i = 0; i < 3; ++i)
        e[i] = w.target[i] - 0.5 * (a[i] + b[i]);
    e[3] = rotation[0];
    e[4] = rotation[1];

    // A BLAS dot product may contract multiply/add. Delegate borderline
    // comparisons back to np.linalg.norm with the same error vectors.
    const double pos = std::sqrt(e[0] * e[0] + e[1] * e[1] + e[2] * e[2]);
    const double rot = std::sqrt(e[3] * e[3] + e[4] * e[4]);
    const bool boundary = std::abs(pos - 1e-4) <= 1e-16 || std::abs(rot - 1e-4) <= 1e-16;
    if (!boundary && pos < 1e-4 && rot < 1e-4)
        return 1;

    mj_comPos(m, d);
    mj_jacGeom(m, d, w.j0, nullptr, w.tips[0]);
    mj_jacGeom(m, d, w.j1, nullptr, w.tips[1]);
    mj_jacSite(m, d, nullptr, w.jacr, w.site);
    for (int col = 0; col < 5; ++col) {
        auto *out = w.jacobian + 5 * col;
        for (int row = 0; row < 3; ++row) {
            const auto index = row * m->nv + w.dof[col];
            out[row] = 0.5 * (w.j0[index] + w.j1[index]);
            if (row < 2)
                out[row + 3] = w.jacr[index];
        }
    }
    return boundary ? 2 : 0;
}

// Linear joint commands in degrees with the reference's subdivision rule.
// The count pass reuses the same arithmetic as the fill pass. Limit the
// frame count to prevent conversion or capacity overflow on invalid inputs.
extern "C" int so101_retime_v1(const double *rows, int n, double step, float *out,
                               int capacity) noexcept {
    if (n < 1 || !(step > 0) || (out && capacity < 1))
        return -1;
    if (out)
        for (int j = 0; j < 6; ++j)
            out[j] = static_cast<float>(rows[j]);
    int count = 1;
    constexpr int limit = std::numeric_limits<int>::max() / 6;
    for (int i = 1; i < n; ++i, rows += 6) {
        double delta[6], maximum = 0;
        for (int j = 0; j < 6; ++j) {
            delta[j] = rows[6 + j] - rows[j];
            if (!std::isfinite(delta[j]))
                return -1;
            maximum = std::max(maximum, std::abs(delta[j]));
        }
        const double subdivisions = std::max(1., std::ceil(maximum / step));
        if (subdivisions > limit - count)
            return -1;
        const int pieces = static_cast<int>(subdivisions);
        if (out) {
            if (pieces > capacity - count)
                return -1;
            for (int k = 1; k <= pieces; ++k) {
                const double t = static_cast<double>(k) / pieces;
                for (int j = 0; j < 6; ++j)
                    out[6 * (count + k - 1) + j] = static_cast<float>(rows[j] + t * delta[j]);
            }
        }
        count += pieces;
    }
    return count;
}
