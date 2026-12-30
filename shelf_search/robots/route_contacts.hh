#pragma once

#include <array>
#include <cstdlib>
#include <cstring>
#include <mujoco/mujoco.h>

namespace shelf::routes {
// A query-local view for VAMP only. Filter irrelevant pairs before narrow
// phase. The original model, simulation and final path checks are untouched.
// Preserve all arm self contacts and all payload/fixture contacts. Each
// adapter supplies its existing rule for intentional attachment contacts.
class RouteContacts {
    static constexpr int capacity = 256;
    std::array<int, capacity> type_, affinity_, body_type_{}, body_affinity_{};
    mjModel view_;
    const mjModel *model_;

  public:
    RouteContacts(const RouteContacts &) = delete;
    RouteContacts &operator=(const RouteContacts &) = delete;

    template <class Exempt>
    RouteContacts(const mjModel *m, const unsigned char *arm, int held, Exempt exempt) : model_(m) {
        const auto *ref = std::getenv("SHELF_VAMP_REFERENCE");
        if ((ref && std::strcmp(ref, "1") == 0) || m->ngeom > capacity || m->nbody > capacity ||
            m->npair || m->nflex || mjcb_contactfilter || (m->opt.enableflags & mjENBL_SLEEP))
            return;
        for (size_t g = 0; g < size_t(m->ngeom); ++g) {
            const int t = m->geom_contype[g], a = m->geom_conaffinity[g];
            if (!t && !a) {
                type_[g] = affinity_[g] = 0;
                continue;
            }
            // Custom masks must retain their original semantics.
            const auto b = size_t(m->geom_bodyid[g]);
            if (t != 1 || a != 1 || m->body_contype[b] != 1 || m->body_conaffinity[b] != 1)
                return;
            // Bits 1 and 2 identify arm and payload. Stationary geometry
            // accepts either, but never generates stationary-only contacts.
            type_[g] = int(g) == held ? 2 : (arm[g] ? 1 : 0);
            affinity_[g] = int(g) == held ? 0 : (arm[g] && exempt(arm[g]) ? 1 : 3);
            body_type_[b] |= type_[g];
            body_affinity_[b] |= affinity_[g];
        }
        view_ = *m;
        view_.geom_contype = type_.data();
        view_.geom_conaffinity = affinity_.data();
        view_.body_contype = body_type_.data();
        view_.body_conaffinity = body_affinity_.data();
        model_ = &view_;
    }

    const mjModel *model() const noexcept { return model_; }
};
} // namespace shelf::routes
