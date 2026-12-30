// Phase-aware trajectory validation. A SIMD certificate may only skip an exact
// query when the entire configuration is safe. Ambiguous lanes retain MuJoCo.
#include "../../simd.hh"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <mujoco/mujoco.h>

namespace {
// The model-independent pair table is produced from the same name rules used
// by the Python reference. Floor support is conditional on penetration depth.
enum Rule : unsigned char { collision, ignore, support };

bool exact(const mjModel *m, mjData *d, const double *q, const double *base, const double *offset,
           int palm, const unsigned char *rules, double min_z) {
    std::copy_n(q, 13, d->qpos);
    std::copy_n(base, 7, d->qpos + 13);
    if (offset) {
        mj_kinematics(m, d);
        mju_mulPose(d->qpos + 13, d->qpos + 16, d->xpos + 3 * std::size_t(palm),
                    d->xquat + 4 * std::size_t(palm), offset, offset + 3);
        const auto *xyz = d->qpos + 17;
        if (xyz[0] * xyz[0] + xyz[1] * xyz[1] > 0.030153689607045803)
            return false;
    }
    mj_fwdPosition(m, d);
    for (int i = 0; i < d->ncon; ++i) {
        const auto &c = d->contact[i];
        if (c.geom[0] < 0 || c.geom[1] < 0)
            return false;
        const auto row = std::size_t(c.geom[0]) * std::size_t(m->ngeom);
        auto r = rules[row + std::size_t(c.geom[1])];
        if (r == collision || (r == support && !(c.dist >= -0.0005)))
            return false;
    }
    return d->qpos[15] >= min_z;
}
} // namespace

// Each worker owns one handle. No Python objects or MuJoCo pointers survive
// a query, and the same handle can be used for a different model next time.
extern "C" shelf::SimdWorkspace *iiwa_dense_create_v1() try {
    return new shelf::SimdWorkspace;
} catch (...) {
    return nullptr;
}

extern "C" void iiwa_dense_destroy_v1(shelf::SimdWorkspace *workspace) { delete workspace; }

// Return n on success, otherwise the first invalid index for the caller to
// reproduce the exact Python refusal. No integrator or solver time steps.
extern "C" int iiwa_dense_v2(shelf::SimdWorkspace *workspace, const mjModel *m, mjData *d,
                             const double *rows, int n, const unsigned char *rules, int red,
                             int palm, const double *pose, int attached, int pads, double min_z,
                             int audit, int *counts) try {
    if (m->nq < 20 || m->njnt < 14 || palm <= 0 || palm >= m->nbody || red < 0 || red >= m->ngeom ||
        n <= 0)
        return -1;
    const int object = m->body_jntadr[m->geom_bodyid[red]];
    if (object < 0 || m->jnt_type[object] != mjJNT_FREE || m->jnt_qposadr[object] != 13)
        return -1;
    for (int j = 0; j < 13; ++j)
        if (m->jnt_type[j] != mjJNT_HINGE || m->jnt_qposadr[j] != j)
            return -1;
    double base[7];
    std::copy_n(d->qpos + 13, 7, base);
    const double *offset = attached ? pose : nullptr;
    shelf::Simd kernel(shelf::Chain::IIWA, m, d, nullptr, red, attached ? palm : -1, offset, pads,
                       min_z, workspace);
    for (int start = 0; start < n;) {
        alignas(32) double q[4][13];
        const int size = std::min(4, n - start);
        int valid = size;
        for (int l = 0; l < 4; ++l) {
            std::copy_n(rows + 13 * std::size_t(start + std::min(l, size - 1)), 13, q[l]);
            for (int j = 0; j < 13; ++j) {
                if (!std::isfinite(q[l][j]) || q[l][j] < m->jnt_range[2 * j] ||
                    q[l][j] > m->jnt_range[2 * j + 1])
                    valid = std::min(valid, l);
            }
        }
        if (!valid)
            return start;
        for (int l = valid; l < 4; ++l)
            std::copy_n(q[valid - 1], 13, q[l]);
        unsigned mask = kernel.clear(q);
        for (int l = 0; l < valid; ++l) {
            const int index = start + l;
            // The first pose also establishes static object/fixture validity.
            // The last pose leaves MjData in the reference terminal state.
            const bool certified = (mask & (1u << l)) && index > 0 && index < n - 1;
            ++counts[certified ? 1 : 0];
            if ((!certified || audit) && !exact(m, d, q[l], base, offset, palm, rules, min_z)) {
                if (certified)
                    return -2;
                return index;
            }
        }
        if (valid < size)
            return start + valid;
        start += size;
    }
    return n;
} catch (...) {
    return -3;
}

// Retain the one-shot ABI for the uncached baseline and previous callers.
extern "C" int iiwa_dense_v1(const mjModel *m, mjData *d, const double *rows, int n,
                             const unsigned char *rules, int red, int palm, const double *pose,
                             int attached, int pads, double min_z, int audit, int *counts) {
    return iiwa_dense_v2(nullptr, m, d, rows, n, rules, red, palm, pose, attached, pads, min_z,
                         audit, counts);
}
