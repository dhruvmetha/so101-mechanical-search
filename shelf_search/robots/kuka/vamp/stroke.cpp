// Isolated iiwa stroke/release. Keep the controller arithmetic in the same
// order as motion.run (compile with -ffp-contract=off) and call mj_step once
// per millisecond, including stationary commands.
#include <mujoco/mujoco.h>

#include <algorithm>
#include <cmath>

namespace {
constexpr int arm = 7, robot = 13, command = 8;
constexpr int object = 1;

// Shared with stroke.py. Labels collapse multiple geoms of the same link.
// Each event describes one ordered pair over a phase. A gap distinguishes
// continuous release contact from loss and subsequent recontact.
struct Event {
    double time;
    int a, b, first, last, interrupted;
};

struct Peaks {
    double tau[arm], tilt2, penetration, coupling, speed, tracking;
    int off_gray, joint_limit, quiet;
};

void observe(const mjModel *m, const mjData *d, const double *bounds, Peaks &p) {
    for (int i = 0; i < arm; ++i) {
        p.tau[i] = std::max(p.tau[i], std::abs(d->qfrc_actuator[i] + d->qfrc_gravcomp[i]));
        p.speed = std::max(p.speed, std::abs(d->qvel[i]));
        p.tracking = std::max(p.tracking, std::abs(d->qpos[i] - d->ctrl[i]));
    }
    for (int i = arm; i < robot; i += 2) {
        p.coupling = std::max(p.coupling, std::abs(d->qpos[i] + d->qpos[i + 1]));
    }
    for (int i = 0; i < robot; ++i) {
        if (d->qpos[i] < m->jnt_range[2 * i] - 0.0001 ||
            d->qpos[i] > m->jnt_range[2 * i + 1] + 0.0001) {
            p.joint_limit = 1;
        }
    }
    for (int i = robot; i < m->nq; i += 7) {
        const auto *q = d->qpos + i;
        p.tilt2 = std::max(p.tilt2, q[4] * q[4] + q[5] * q[5]);
        if (i > robot && (q[0] < bounds[0] || q[0] > bounds[1] || std::abs(q[1]) > bounds[2] ||
                          q[2] < bounds[3])) {
            p.off_gray = 1;
        }
    }
}

bool quiet(const mjModel *m, const mjData *d) {
    for (int i = robot; i < m->nv; i += 6) {
        for (int j = 0; j < 6; ++j) {
            if (!(std::abs(d->qvel[i + j]) < (j < 3 ? 0.002 : 0.08)))
                return false;
        }
    }
    return true;
}
} // namespace

extern "C" int iiwa_stroke_v1(const mjModel *m, mjData *d, const double *rows, int nrows,
                              int release, const int *labels, const int *kinds, int floor_id,
                              const double *bounds, Peaks *p, Event *events, int capacity) {
    const auto nq = m->nq - robot;
    if (nq < 7 || nq % 7 || m->nv != robot + 6 * (nq / 7) || m->njnt < robot || m->nu != 10 ||
        m->nflex)
        return -1;
    int count = 0, tick = 0;
    for (int r = 1; r < nrows; ++r, rows += command) {
        double delta[command];
        for (int i = 0; i < command; ++i)
            delta[i] = (rows[i + command] - rows[i]) / 10;
        for (int k = 1; k <= 10; ++k) {
            for (int i = 0; i < arm; ++i)
                d->ctrl[i] = rows[i] + k * delta[i];
            std::fill(d->ctrl + arm, d->ctrl + m->nu, rows[arm] + k * delta[arm]);
            mj_step(m, d);
            ++tick;
            observe(m, d, bounds, *p);
            bool touching = false;
            for (int j = 0; j < d->ncon; ++j) {
                const auto &c = d->contact[j];
                p->penetration = std::max(p->penetration, -c.dist);
                for (int id : c.geom) {
                    if (id < 0 || id >= m->ngeom)
                        return -3;
                }
                int a = labels[c.geom[0]], b = labels[c.geom[1]];
                if (kinds[a] > kinds[b])
                    std::swap(a, b);
                if (kinds[a] == object && b == floor_id)
                    continue;
                touching |= kinds[a] == 0 && kinds[b] == object;

                // Only a handful of distinct non-floor pairs occur per sweep.
                int i = 0;
                while (i < count && (events[i].a != a || events[i].b != b))
                    ++i;
                if (i == count) {
                    if (count == capacity)
                        return -2;
                    events[count++] = {d->time, a, b, tick, tick, 0};
                } else {
                    if (events[i].last + 1 < tick)
                        events[i].interrupted = 1;
                    events[i].last = tick;
                }
            }
            if (release)
                p->quiet = !touching && quiet(m, d) ? p->quiet + 1 : 0;
        }
    }
    return count;
}
