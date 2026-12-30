// Batch the fixed-posture clearance search. Compile with -ffp-contract=off.
#include <cmath>
#include <cstddef>
#include <mujoco/mujoco.h>

namespace {
double offset(const mjModel *m, mjData *d, const int *hand, int count, int object, double front,
              double ux, double uy) {
    // The cylinder is centered on its free joint. Translation changes only
    // its geom center for mj_geomDistance. The orientation, height and hand
    // transforms already come from the node's forward pass.
    double *center = d->geom_xpos + 3 * object;
    const auto clear = [&](double distance) {
        center[0] = front + ux * distance;
        center[1] = 0.0 + uy * distance;
        for (int i = 0; i < count; ++i) {
            const int g = hand[i];
            // Disjoint bounding spheres cannot violate the 5 mm threshold.
            const double bound = m->geom_rbound[g] + m->geom_rbound[object] + 0.006;
            if (mju_dist3(d->geom_xpos + 3 * g, center) > bound)
                continue;
            if (!(mj_geomDistance(m, d, g, object, 0.006, nullptr) >= 0.005))
                return false;
        }
        return true;
    };
    double lo = 0, hi = 0.14;
    if (!clear(hi)) {
        hi = 0.30;
        if (!clear(hi))
            return 0;
    }
    for (int i = 0; i < 11; ++i) {
        const double mid = (lo + hi) / 2;
        if (clear(mid))
            hi = mid;
        else
            lo = mid;
    }
    return hi;
}
} // namespace

// Draws are (x, y, ux, uy, length, sideways, extra_back). Zero offset
// denotes refusal. Otherwise return the offset and both XY endpoints.
extern "C" bool iiwa_sample_v1(const mjModel *m, mjData *d, const int *hand, int count,
                               double front, std::size_t n, const int *objects, const double *draws,
                               double *out) {
    if (count < 1 || count > m->ngeom)
        return false;
    for (int j = 0; j < count; ++j)
        if (hand[j] < 0 || hand[j] >= m->ngeom)
            return false;
    for (std::size_t i = 0; i < n; ++i, draws += 7, out += 5) {
        const int object = objects[i];
        if (object < 0 || object >= m->ngeom || m->geom_type[object] != mjGEOM_CYLINDER ||
            !mju_isZero(m->geom_pos + 3 * object, 3))
            return false;
        double *center = d->geom_xpos + 3 * object;
        const double x = center[0], y = center[1], ux = draws[2], uy = draws[3];
        const double back = offset(m, d, hand, count, object, front, ux, uy);
        center[0] = x;
        center[1] = y;
        out[0] = back;
        out[1] = draws[0] - (back + draws[6]) * ux + draws[5] * -uy;
        out[2] = draws[1] - (back + draws[6]) * uy + draws[5] * ux;
        out[3] = out[1] + draws[4] * ux;
        out[4] = out[2] + draws[4] * uy;
    }
    return true;
}
