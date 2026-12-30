// SO-101 command layout and collision policies. The probe and all scratch
// storage are owned by the calling environment. This code never advances time.
#include "../../../obstruction.hh"
#include "../../../simd.hh"
#include <optional>
#include <array>
#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace {
enum Role : unsigned char { Arm = 1, Shelf = 2, Cylinder = 4 };
enum Query { Entry, Approach, Margin, Carry, Blockers };
enum Status { Clear, Obstacle, Tilt, ArmCollision, PayloadCollision };

struct Path {
    const int *addresses; // six joints, red free joint, wrist, red geom, board
    const double *offset;
    const unsigned char *roles;
    double min_vertical, board_epsilon;
    int count, query, attached;

    bool valid(const mjModel *m) const {
        if (count <= 0 || query < Entry || query > Blockers || m->nflex)
            return false;
        for (int i = 0; i < 6; ++i)
            if (addresses[i] < 0 || addresses[i] >= m->nq)
                return false;
        return addresses[6] >= 0 && addresses[6] <= m->nq - 7 && addresses[7] > 0 &&
               addresses[7] < m->nbody && addresses[8] >= 0 && addresses[8] < m->ngeom &&
               addresses[9] >= 0 && addresses[9] < m->ngeom && (query != Carry || attached);
    }

    void place(const mjModel *m, mjData *d, const double *row) const {
        for (int j = 0; j < 6; ++j)
            d->qpos[addresses[j]] = row[j];
        if (attached) {
            mj_kinematics(m, d);
            double *red = d->qpos + addresses[6];
            const int wrist = addresses[7];
            mju_mulPose(red, red + 3, d->xpos + 3 * wrist, d->xquat + 4 * wrist, offset,
                        offset + 3);
        }
    }

    Status classify(int a, int b, double distance) const {
        const int red = addresses[8];
        if (query == Carry) {
            if (a == red || b == red) {
                const int other = a == red ? b : a;
                if ((roles[other] & Arm) || (other == addresses[9] && distance >= -board_epsilon))
                    return Clear;
                return PayloadCollision;
            }
            return ((roles[a] | roles[b]) & Arm) ? ArmCollision : Clear;
        }
        if (!(roles[a] & Arm))
            std::swap(a, b);
        if (!(roles[a] & Arm) || (query == Approach && b == red))
            return Clear;
        return ((roles[b] & Shelf) || (query != Margin && (roles[b] & Cylinder))) ? Obstacle
                                                                                  : Clear;
    }
};
} // namespace

extern "C" int so101_geometry_v1(const mjModel *m, mjData *d, const Path *path, const double *rows,
                                 int *result, const int *moving, int size,
                                 const unsigned char *gray, unsigned char *hits, int capacity,
                                 double *positions, double *rotations) noexcept try {
    if (!path->valid(m) || size <= 0 || size > m->ngeom)
        return -1;
    for (int j = 0; j < size; ++j)
        if (moving[j] < 0 || moving[j] >= m->ngeom)
            return -1;
    const bool scanning = path->query == Blockers;
    if (scanning && capacity != path->count / 2 + 1)
        return -1;
    shelf::ObstructionScan scan{
        moving,   size,      gray,      hits,
        capacity, positions, rotations, scanning && shelf::can_filter(m, moving, size, gray)};
    // A certificate may skip only an interior, unambiguous configuration.
    // Blocker scans always need geometry and carry needs the exact final pose.
    const auto enabled = [](const char *name) {
        const auto *v = std::getenv(name);
        return v && std::strcmp(v, "1") == 0;
    };
    std::optional<shelf::Simd> kernel;
    const bool audit = enabled("SO101_SIMD_AUDIT");
    const int red = path->addresses[8];
    bool compatible = !scanning && path->count > 2 && enabled("SO101_SIMD");
    for (int j = 0; j < 6; ++j)
        compatible &= path->addresses[j] == j;
    if (path->attached)
        compatible &= path->query == Carry && m->geom_quat[4 * red] == 1 &&
                      mju_norm3(m->geom_quat + 4 * red + 1) == 0 &&
                      path->min_vertical <= 0.939692621;
    if (compatible) {
        auto &workspace = shelf::SimdWorkspace::dense();
        std::array<unsigned char, 256> arm{};
        if (m->ngeom <= static_cast<int>(arm.size())) {
            for (int i = 0; i < m->ngeom; ++i)
                arm[size_t(i)] = path->roles[i] & Arm;
            kernel.emplace(shelf::Chain::SO101, m, d, arm.data(), red,
                           path->attached ? path->addresses[7] : -1, path->offset,
                           path->query == Approach || path->query == Carry, -INFINITY, &workspace);
        }
    }
    unsigned mask = 0;
    for (int i = 0; i < path->count; ++i, rows += 6) {
        if (kernel && i % 4 == 0) {
            double q[4][13]{};
            for (int l = 0; l < 4; ++l)
                std::copy_n(rows + 6 * std::min(l, path->count - i - 1), 6, q[l]);
            mask = kernel->clear(q);
        }
        const bool certified = (mask & (1u << (i % 4))) && i > 0 && i < path->count - 1;
        if (certified && !audit)
            continue;
        path->place(m, d, rows);
        if (scanning) {
            if (!scan.observe(m, d, i % 2 == 0 || i == path->count - 1))
                return -2;
            continue;
        }
        result[0] = i;
        if (path->query == Carry) {
            mj_fwdKinematics(m, d);
            if (d->geom_xmat[9 * path->addresses[8] + 8] < path->min_vertical)
                return certified ? -3 : Tilt;
        } else {
            mj_kinematics(m, d);
        }
        mj_collision(m, d);
        for (int j = 0; j < d->ncon; ++j) {
            const auto &c = d->contact[j];
            const int a = c.geom[0], b = c.geom[1];
            if (a < 0 || b < 0)
                return -2;
            const auto hit = path->classify(a, b, c.dist);
            if (hit != Clear) {
                result[1] = a;
                result[2] = b;
                return certified ? -3 : hit;
            }
        }
    }
    result[0] = scan.frame;
    return Clear;
} catch (...) {
    return -4;
}
