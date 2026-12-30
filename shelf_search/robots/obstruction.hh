#pragma once
#include "bounds.hh"
#include <algorithm>
#include <cmath>
#include <mujoco/mujoco.h>

namespace shelf {
struct Bounds {
    double center[3], half[3];

    Bounds(const mjModel *m, const mjData *d, int id) {
        const double *box = m->geom_aabb + 6 * id;
        const double *rot = d->geom_xmat + 9 * id;
        mju_mulMatVec3(center, rot, box);
        for (int i = 0; i < 3; ++i) {
            center[i] += d->geom_xpos[3 * id + i];
            half[i] = 0;
            for (int j = 0; j < 3; ++j)
                half[i] += std::abs(rot[3 * i + j]) * box[3 + j];
        }
    }

    bool overlaps(const Bounds &b) const {
        // Expand outward to keep floating-point boundary cases in MuJoCo.
        for (int i = 0; i < 3; ++i)
            if (std::abs(center[i] - b.center[i]) > half[i] + b.half[i] + 1e-9)
                return false;
        return true;
    }
};

inline bool can_filter(const mjModel *m, const int *arm, int narm, const unsigned char *gray) {
    // Explicit pairs and contact margins can generate contacts at a distance.
    if (m->npair || m->nflex || m->opt.ccd_tolerance > 1e-8 ||
        (m->opt.disableflags & mjDSBL_NATIVECCD) ||
        (m->opt.enableflags & (mjENBL_OVERRIDE | mjENBL_SLEEP)))
        return false;
    for (int g = 0; g < m->ngeom; ++g)
        if ((gray[g] || std::find(arm, arm + narm, g) != arm + narm) &&
            (m->geom_margin[g] != 0 || m->geom_gap[g] != 0 || m->geom_type[g] == mjGEOM_PLANE))
            return false;
    return true;
}

// AABB corners overlap frequently for neighbouring cylinders. Test one more
// separating plane normal to the radial offset from the obstacle's axis.
// All projections use the current pose, including tilt during extraction.
// Inconclusive pairs still go through the full MuJoCo collision pipeline.
inline double extent(const mjModel *m, const mjData *d, int id, const double *normal) {
    const double *size = m->geom_size + 3 * id;
    if (m->geom_type[id] == mjGEOM_SPHERE)
        return size[0];
    double n[3];
    mju_mulMatTVec3(n, d->geom_xmat + 9 * id, normal);
    if (m->geom_type[id] == mjGEOM_CYLINDER)
        return size[0] * std::sqrt(n[0] * n[0] + n[1] * n[1]) + size[1] * std::abs(n[2]);
    const double *half = m->geom_aabb + 6 * id + 3;
    return half[0] * std::abs(n[0]) + half[1] * std::abs(n[1]) + half[2] * std::abs(n[2]);
}

inline bool radial_clear(const mjModel *m, const mjData *d, int g, const Bounds &obstacle, int id,
                         const Bounds &moving) {
    if (m->geom_type[g] != mjGEOM_CYLINDER)
        return false;
    const auto *rot = d->geom_xmat + 9 * g;
    const double axis[] = {rot[2], rot[5], rot[8]};
    double delta[3], normal[3];
    mju_sub3(delta, moving.center, obstacle.center);
    mju_addScl3(normal, delta, axis, -mju_dot3(delta, axis));
    constexpr double guard = 2e-5; // Same conservative allowance as the SIMD checker.
    if (mju_normalize3(normal) < guard)
        return false;
    const double limit = mju_dot3(delta, normal) - extent(m, d, g, normal) - guard;
    if (limit > extent(m, d, id, normal))
        return true;
    // A finger's box can overlap even when the convex hull is clear. The
    // minimum of a linear projection on that hull is attained at a vertex.
    if (m->geom_type[id] != mjGEOM_MESH)
        return false;
    const int mesh = m->geom_dataid[id];
    if (mesh < 0 || mesh >= m->nmesh || m->mesh_vertnum[mesh] <= 0)
        return false;
    double local[3];
    mju_mulMatTVec3(local, d->geom_xmat + 9 * id, normal);
    const double threshold = mju_dot3(m->geom_aabb + 6 * id, local) - limit;
    const auto *v = m->mesh_vert + 3 * m->mesh_vertadr[mesh];
    for (int i = 0; i < m->mesh_vertnum[mesh]; ++i, v += 3)
        if (!(v[0] * local[0] + v[1] * local[1] + v[2] * local[2] > threshold))
            return false;
    return true;
}

inline bool needs_collision(const mjModel *m, const mjData *d, const int *arm, int narm,
                            const unsigned char *gray, const unsigned char *hits) {
    for (int g = 0; g < m->ngeom; ++g) {
        if (!gray[g] || hits[g] || separated(m, d, arm, narm, g, 0.))
            continue;
        Bounds obstacle(m, d, g);
        for (int i = 0; i < narm; ++i) {
            const int id = arm[i];
            const double maxdist = m->geom_rbound[id] + m->geom_rbound[g] + 1e-9;
            double delta[3];
            mju_sub3(delta, d->geom_xpos + 3 * id, d->geom_xpos + 3 * g);
            if (mju_dot3(delta, delta) > maxdist * maxdist)
                continue;
            const Bounds moving(m, d, id);
            if (obstacle.overlaps(moving) && !radial_clear(m, d, g, obstacle, id, moving))
                return true;
        }
    }
    return false;
}

// Borrows one phase's caller-owned buffers. Both arms use the same exact
// fallback, accumulating blockers even after the first contact.
struct ObstructionScan {
    const int *arm;
    int narm;
    const unsigned char *gray;
    unsigned char *hits;
    int capacity;
    double *positions, *rotations;
    bool filter;
    int frame = 0;

    bool observe(const mjModel *m, mjData *d, bool sample) {
        const auto moving = [this](int id) { return std::find(arm, arm + narm, id) != arm + narm; };
        mj_fwdKinematics(m, d);
        if (!filter || shelf::needs_collision(m, d, arm, narm, gray, hits)) {
            mj_collision(m, d);
            for (int j = 0; j < d->ncon; ++j) {
                const auto &c = d->contact[j];
                int a = c.geom[0], b = c.geom[1];
                if (a < 0 || b < 0)
                    return false;
                if (gray[b] && moving(a))
                    hits[b] = 1;
                if (gray[a] && moving(b))
                    hits[a] = 1;
            }
        }
        if (capacity && sample) {
            if (frame >= capacity)
                return false;
            for (int j = 0; j < narm; ++j) {
                const auto at = size_t(frame) * size_t(narm) + size_t(j);
                std::copy_n(d->geom_xpos + 3 * arm[j], 3, positions + 3 * at);
                std::copy_n(d->geom_xmat + 9 * arm[j], 9, rotations + 9 * at);
            }
            ++frame;
        }
        return true;
    }
};
} // namespace shelf
