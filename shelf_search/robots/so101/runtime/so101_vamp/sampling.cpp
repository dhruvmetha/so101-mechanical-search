// Static approach probe used by the SO-101 push-start bisection.
#include <mujoco/mujoco.h>
#include <cstddef>
#include <algorithm>
#include <cmath>
#include "../../../bounds.hh"

extern "C" int so101_sample_v2(const mjModel *model, mjData *probe, const int *adr,
                              const unsigned char *arm, int target, double grip,
                              std::size_t count, const double *angles, int *masks) {
    if (target < 0 || target >= model->ngeom)
        return -1;
    for (int j = 0; j < 6; ++j)
        if (adr[j] < 0 || adr[j] >= model->nq)
            return -1;

    // Only arm-target pairs matter. Restrict the broad phase on a private
    // model view. Keep MuJoCo's geom filters, margins and narrow phase.
    mjModel view = *model;
    view.body_contype = masks;
    view.body_conaffinity = masks + model->nbody;
    for (int b = 0; b < model->nbody; ++b) {
        view.body_contype[b] = 0;
        view.body_conaffinity[b] = 0;
    }
    auto *moving = masks + 2 * model->nbody;
    int size = 0;
    double margin = 0;
    bool filter = model->npair == 0 && model->nflex == 0 &&
                  model->geom_type[target] == mjGEOM_CYLINDER &&
                  model->opt.ccd_tolerance <= 1e-8 &&
                  !(model->opt.enableflags & (mjENBL_OVERRIDE | mjENBL_SLEEP)) &&
                  !(model->opt.disableflags & mjDSBL_NATIVECCD);
    for (int g = 0; g < model->ngeom; ++g) {
        if (!arm[g]) continue;
        view.body_contype[model->geom_bodyid[g]] = 1;
        moving[size++] = g;
        margin = std::max(margin, std::abs(model->geom_margin[g]) + std::abs(model->geom_gap[g]));
        if (model->geom_type[g] == mjGEOM_PLANE) filter = false;
    }
    margin += std::abs(model->geom_margin[target]) + std::abs(model->geom_gap[target]);
    view.body_conaffinity[model->geom_bodyid[target]] = 1;
    probe->qpos[adr[5]] = grip;
    for (std::size_t i = 0; i < count; ++i, angles += 5) {
        for (int j = 0; j < 5; ++j)
            probe->qpos[adr[j]] = angles[j];
        mj_kinematics(&view, probe);
        if (filter && shelf::separated(model, probe, moving, size, target, margin))
            continue;
        mj_collision(&view, probe);
        for (int k = 0; k < probe->ncon; ++k) {
            const auto *g = probe->contact[k].geom;
            if ((g[0] == target && g[1] >= 0 && arm[g[1]]) ||
                (g[1] == target && g[0] >= 0 && arm[g[0]]))
                return 0;
        }
    }
    return 1;
}
