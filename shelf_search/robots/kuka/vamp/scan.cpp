// One nominal trajectory phase. Only blocker identities and (optionally)
// sampled geom transforms are observable. No forces or integration are needed.
#include "../../obstruction.hh"

extern "C" int iiwa_scan_v1(const mjModel *m, mjData *d, const double *rows, int n,
                            const double *base, int palm, const double *payload, int held,
                            const int *arm, int narm, const unsigned char *gray,
                            unsigned char *hits, int capacity, double *positions,
                            double *rotations) try {
    if (n <= 0 || m->nq < 20 || m->njnt < 14 || palm <= 0 || palm >= m->nbody || narm <= 0 ||
        narm > m->ngeom || (capacity && capacity != n / 2 + 1))
        return -1;
    for (int k = 0; k < narm; ++k) {
        if (arm[k] < 0 || arm[k] >= m->ngeom)
            return -1;
    }
    shelf::ObstructionScan scan{
        arm,      narm,      gray,      hits,
        capacity, positions, rotations, shelf::can_filter(m, arm, narm, gray)};
    for (int i = 0; i < n; ++i) {
        const double *q = rows + 13 * static_cast<size_t>(i);
        for (int j = 0; j < 13; ++j)
            if (!std::isfinite(q[j]) || q[j] < m->jnt_range[2 * j] ||
                q[j] > m->jnt_range[2 * j + 1])
                return -2;
        std::copy_n(q, 13, d->qpos);
        std::copy_n(base, 7, d->qpos + 13);
        if (held) {
            mj_kinematics(m, d);
            mju_mulPose(d->qpos + 13, d->qpos + 16, d->xpos + 3 * palm, d->xquat + 4 * palm,
                        payload, payload + 3);
            const double *r = d->qpos + 17;
            if (r[0] * r[0] + r[1] * r[1] > 0.030153689607045803)
                return -3;
        }
        if (!scan.observe(m, d, i % 2 == 0 || i == n - 1))
            return -4;
    }
    return scan.frame;
} catch (...) {
    return -5;
}
