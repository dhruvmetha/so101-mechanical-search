// VAMP configuration-space search with MJCF narrow-phase collision checking.
// All fixed joints, gripper opening, and movable objects live in a private
// MjData.
#include "../../route_block.hh"
#include "../../route_contacts.hh"
#include "../../routes.hh"
#include "../../simd.hh"
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mujoco/mujoco.h>
#include <optional>
#include <random>

namespace {
constexpr size_t N = 7, W = vamp::FloatVectorWidth;
using Q = vamp::FloatVector<N>;
using World = vamp::collision::Environment<vamp::FloatVector<W>>;
bool enabled(const char *name) {
    const char *value = std::getenv(name);
    return value && std::strcmp(value, "1") == 0;
}
struct Query {
    const mjModel *m;
    mjData *d;
    const int *addresses;
    const unsigned char *arm;
    const int *held;      // geom id, free qpos address, carrier body id, board id
    const double *offset; // xyz, wxyz in carrier frame
    int checks = 0;
    std::optional<shelf::Simd> kernel{};
    bool audit = false;
    bool mismatch = false;

    void prepare(const mjModel *source, bool nested) {
        if (!enabled("KUKA_SIMD") || m->nq < 13)
            return;
        for (size_t j = 0; j < N; ++j)
            if (addresses[j] != int(j))
                return;
        audit = enabled("KUKA_SIMD_AUDIT");
        auto &workspace = shelf::SimdWorkspace::routes();
        kernel.emplace(shelf::Chain::IIWA, source, d, arm, held[0], held[2], offset, held[0] >= 0,
                       -INFINITY, nested ? nullptr : &workspace);
    }

    bool valid(const float *q, int *pair = nullptr) {
        ++checks;
        for (size_t j = 0; j < N; ++j)
            d->qpos[addresses[j]] = q[j];
        const int red = held[0];
        if (red >= 0) {
            mj_kinematics(m, d);
            auto *target = d->qpos + held[1];
            mju_mulPose(target, target + 3, d->xpos + 3 * held[2], d->xquat + 4 * held[2], offset,
                        offset + 3);
            // The shelf benchmark limits tilt to 20 degrees.
            if (target[4] * target[4] + target[5] * target[5] > 0.0301536896070458) {
                if (pair) {
                    pair[0] = red;
                    pair[1] = -2;
                }
                return false;
            }
        }
        mj_fwdPosition(m, d);
        for (int i = 0; i < d->ncon; ++i) {
            auto *g = d->contact[i].geom;
            if (red >= 0 && (g[0] == red || g[1] == red)) {
                const int other = (g[0] == red ? g[1] : g[0]);
                // Attachment contact is intentional. Only pads.

                if (other >= 0 && arm[other] == 2)
                    continue;
                // Pull starts lifted. No board exemption.
                if (pair) {
                    pair[0] = g[0];
                    pair[1] = g[1];
                }
                return false;
            }
            if ((g[0] >= 0 && arm[g[0]]) || (g[1] >= 0 && arm[g[1]])) {
                if (pair) {
                    pair[0] = g[0];
                    pair[1] = g[1];
                }
                return false;
            }
        }
        return true;
    }
};
thread_local Query *scene = nullptr;
struct IIWA {
    static constexpr size_t dimension = N;
    using Configuration = Q;
    struct alignas(vamp::FloatVectorAlignment) ConfigurationBuffer : std::array<float, W> {};
    template <size_t R> using ConfigurationBlock = vamp::FloatVector<R, N>;
    template <size_t R>
    static bool fkcc(const vamp::collision::Environment<vamp::FloatVector<R>> &,
                     const ConfigurationBlock<R> &block) {
        static_assert(R == W);
        return shelf::routes::validate_block<R, N, 13>(scene, block.to_array());
    }
    template <size_t R>
    static bool fkcc_attach(const World &world, const ConfigurationBlock<R> &block) {
        // The carrier-relative pose and pad exemptions live in the query.
        return fkcc<R>(world, block);
    }
};

constexpr size_t resolution = 256;
} // namespace

// Status 1/2 = colliding start/goal, 3 = budget exhausted, 4 = invalid edge.
extern "C" int iiwa_solve_v2(const mjModel *model, mjData *probe, const int *addresses,
                             const unsigned char *arm, const double *limits, const float *start,
                             const float *goal, unsigned seed, int iterations, float *out,
                             int *info, const int *held, const double *offset) try {
    if (iterations <= 0)
        return 6;
    Query query{model, probe, addresses, arm, held, offset};
    const shelf::routes::RouteContacts contacts(model, arm, held[0],
                                                [](auto role) { return role == 2; });
    query.m = contacts.model();
    if (!query.valid(start, info + 3))
        return 1;
    if (!query.valid(goal, info + 3))
        return 2;
    query.prepare(model, scene != nullptr);
    struct Reset {
        Query *outer;
        ~Reset() { scene = outer; }
    } reset{scene};
    scene = &query;
    World world{};
    if (query.kernel && held[0] >= 0)
        world.attachments.emplace(Eigen::Isometry3f::Identity());
    vamp::planning::RRTCSettings settings;
    settings.range = .10f;
    settings.max_iterations = static_cast<size_t>(iterations);
    settings.max_samples = 4096;
    settings.dynamic_domain = false;
    using Solver = shelf::routes::Solver<IIWA, resolution>;
    return Solver{world, settings, query.checks, query.mismatch, out, info, 6}.solve(
        start, goal, seed, limits, reset.outer != nullptr);
} catch (...) {
    return 6;
}
