// Isolated SO-101 search only. Keep each interpolated control operation in
// Monitor.apply order and build with -ffp-contract=off.
#include <mujoco/mujoco.h>

#include <algorithm>
#include <cmath>

namespace {
constexpr int gray = 1, red = 4, shelf = 8, wall = 16;
constexpr int arm = 1, cylinder = 2;

// Shared with stroke.py. A possible terminal frame returns to ShelfEnv for
// exact failure precedence, tilt rounding, grasp and success streak checks.
struct Settings {
    int rows, substeps, linear, release, waits, rest_frames, objects, tip_a, tip_b;
    double speed, spin, front, back, half_width, tilt_guard;
};

struct Trace {
    double peak, jam, velocity2, sin2, tip[3], force[6];
    int bits, first, hit, violation, frames, quiet, contacts;
};

double squared(const double *v) { return v[0] * v[0] + v[1] * v[1] + v[2] * v[2]; }
} // namespace

extern "C" int so101_stroke_v2(const mjModel *m, mjData *d, const Settings *config,
                               const double *targets, const unsigned char *tags,
                               const unsigned char *roles, const int *objects, int *last_seen,
                               double *forces, unsigned char *walls, double *motion, Trace *trace) {
    const auto &s = *config;
    auto &t = *trace;
    const auto n = m->ngeom;
    if (m->nu != 6 || m->nflex || s.tip_a < 0 || s.tip_a >= n || s.tip_b < 0 || s.tip_b >= n)
        return -1;
    for (int i = 0; i < s.objects; ++i) {
        const auto *obj = objects + 3 * i;
        if (obj[0] < 0 || obj[0] >= n || obj[1] < 0 || obj[1] > m->nq - 7 || obj[2] < 0 ||
            obj[2] > m->nv - 6)
            return -1;
    }
    while (t.frames < s.rows + s.waits) {
        if (t.frames == s.release && !(t.bits & gray))
            break;
        const bool waiting = t.frames >= s.rows;
        if (waiting && (!(t.bits & gray) || (t.bits & red) || t.quiet >= s.rest_frames))
            break;
        const auto *target = targets + 6 * std::min(t.frames, s.rows - 1);
        double start[6], delta[6];
        for (int j = 0; j < 6; ++j) {
            start[j] = d->ctrl[j];
            delta[j] = target[j] - start[j];
            if (!s.linear)
                d->ctrl[j] = target[j];
        }
        t.hit = -1;
        for (int k = 1; k <= s.substeps; ++k) {
            if (s.linear) {
                const double u = static_cast<double>(k) / s.substeps;
                for (int j = 0; j < 6; ++j)
                    d->ctrl[j] = k == s.substeps ? target[j] : start[j] + delta[j] * u;
            }
            mj_step(m, d);
            const int tick = t.frames * s.substeps + k;
            int bits = 0, direct = -1, reversed = -1;
            for (int j = 0; j < d->ncon; ++j) {
                const auto &c = d->contact[j];
                const int a = c.geom[0], b = c.geom[1];
                if (a < 0 || a >= n || b < 0 || b >= n)
                    return -1;
                const int kind = tags[a * n + b];
                bits |= kind;
                mj_contactForce(m, d, j, t.force);
                t.peak = std::max(t.peak, t.force[0]);
                if (kind & shelf) {
                    // arm_hit scans all arm-first contacts before shelf-first.
                    if (roles[a] == arm && direct < 0)
                        direct = b;
                    if (roles[b] == arm && reversed < 0)
                        reversed = a;
                }
                if (kind & (gray | red | wall)) {
                    const int obj = roles[a] == cylinder ? a : b;
                    if (kind & wall) {
                        walls[obj] = 1;
                    } else {
                        if (t.first < 0)
                            t.first = obj;
                        forces[obj] += t.force[0];
                        if (s.release >= 0 && t.frames >= s.release) {
                            // The first separation substep establishes the set.
                            // Duplicated contact points count as a single pair.
                            int &last = last_seen[std::min(a, b) * n + std::max(a, b)];
                            if (tick > s.release * s.substeps + 1 && last < tick - 1)
                                t.violation = 1;
                            last = tick;
                        }
                    }
                }
            }
            t.bits |= bits;
            if (t.hit < 0)
                t.hit = direct >= 0 ? direct : reversed;
            for (int i = 0; i < s.objects; ++i) {
                const auto *obj = objects + 3 * i;
                const int id = obj[0];
                t.peak = std::max(t.peak, forces[id]);
                if (walls[id])
                    t.jam = std::max(t.jam, forces[id]);
                forces[id] = 0;
                walls[id] = 0;
                const auto *q = d->qpos + obj[1];
                t.sin2 = std::max(t.sin2, q[4] * q[4] + q[5] * q[5]);
                t.velocity2 = std::max(t.velocity2, squared(d->qvel + obj[2]));
            }
            const bool contact = tick > 1 && (bits & (gray | red));
            for (int j = 0; j < 3; ++j) {
                const double tip =
                    (d->geom_xpos[3 * s.tip_a + j] + d->geom_xpos[3 * s.tip_b + j]) * 0.5;
                if (contact)
                    motion[3 * t.contacts + j] = tip - t.tip[j];
                t.tip[j] = tip;
            }
            t.contacts += contact;
        }
        ++t.frames;
        bool check = t.hit >= 0, quiet = true;
        for (int i = 0; i < s.objects; ++i) {
            const auto *obj = objects + 3 * i;
            const auto *q = d->qpos + obj[1];
            // ShelfEnv.tilt reads xmat from mj_step, not the new quaternion.
            const auto z = d->xmat[9 * m->geom_bodyid[obj[0]] + 8];
            if (!(z > s.tilt_guard && q[0] >= s.front && q[0] <= s.back &&
                  std::abs(q[1]) <= s.half_width))
                check = true;
            if (waiting) {
                const auto *v = d->qvel + obj[2];
                quiet &= std::sqrt(squared(v)) <= s.speed && std::sqrt(squared(v + 3)) <= s.spin;
            }
        }
        if (waiting)
            t.quiet = quiet ? t.quiet + 1 : 0;
        if (check)
            return 1;
    }
    return 0;
}
