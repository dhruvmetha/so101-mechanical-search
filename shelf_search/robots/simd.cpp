// Four double-precision configurations per AVX2 vector. The separating axes
// below are sufficient tests only. Ambiguities go to MuJoCo in sample order.
#include "simd.hh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <immintrin.h>
#include <array>

namespace shelf {
namespace {
using V = __m256d;
struct Vec {
    V x, y, z;
};
struct Frame {
    Vec p, axis[3];
}; // local axes as world-space columns
constexpr int max_bodies = 22;
constexpr double guard = 2e-5; // 20 microns, well above FK and CCD tolerances

V splat(double a) { return _mm256_set1_pd(a); }
V abs4(V a) { return _mm256_andnot_pd(splat(-0.), a); }
unsigned gt(V a, V b) {
    return static_cast<unsigned>(_mm256_movemask_pd(_mm256_cmp_pd(a, b, _CMP_GT_OQ)));
}
Vec operator+(Vec a, Vec b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec operator-(Vec a, Vec b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec operator*(Vec a, V b) { return {a.x * b, a.y * b, a.z * b}; }
V dot(Vec a, Vec b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec rotate(const Frame &a, Vec b) { return a.axis[0] * b.x + a.axis[1] * b.y + a.axis[2] * b.z; }
Frame compose(const Frame &a, const Frame &b) {
    return {a.p + rotate(a, b.p),
            {rotate(a, b.axis[0]), rotate(a, b.axis[1]), rotate(a, b.axis[2])}};
}
Vec broadcast(const double *a) { return {splat(a[0]), splat(a[1]), splat(a[2])}; }
Frame frame(const double *p, const double *quat) {
    double r[9];
    mju_quat2Mat(r, quat);
    Frame f{broadcast(p), {}};
    for (int i = 0; i < 3; ++i)
        f.axis[i] = {splat(r[i]), splat(r[i + 3]), splat(r[i + 6])};
    return f;
}

// Range halve before evaluating the Taylor series. For |q| <= 3.2,
// |q/2|^20/20! < 5.0e-15. Recover the full rotation via double angles.
void hinge(Frame &f, V q) {
    V x = q * splat(.5), y = x * x;
    V s = splat(1.), c = splat(1.);
    for (int i = 18; i >= 2; i -= 2) {
        s = splat(1.) + (y * splat(-1. / (i * (i + 1)))) * s;
        c = splat(1.) + (y * splat(-1. / (i * (i - 1)))) * c;
    }
    s *= x;
    const V cs = c * c - s * s, sn = (s + s) * c;
    const Vec a = f.axis[0], b = f.axis[1];
    f.axis[0] = a * cs + b * sn;
    f.axis[1] = b * cs - a * sn;
}

struct Bound {
    size_t geom;
    int body, type;
    Frame local;
    double radius, half[3];
};
struct Pair {
    unsigned a, b;
    double distance2;
};

// AABB in geom coordinates encloses the full mesh, including its convex
// hull. Cylinder projections use the curved surface, avoiding corner overhang.
V projection(const Bound &g, const Frame &f, Vec axis) {
    if (g.type == mjGEOM_SPHERE)
        return splat(g.radius);
    V x = dot(axis, f.axis[0]), y = dot(axis, f.axis[1]), z = dot(axis, f.axis[2]);
    if (g.type == mjGEOM_CYLINDER)
        return _mm256_sqrt_pd(x * x + y * y) * splat(g.half[0]) + abs4(z) * splat(g.half[2]);
    return abs4(x) * splat(g.half[0]) + abs4(y) * splat(g.half[1]) + abs4(z) * splat(g.half[2]);
}

unsigned separate(const Bound &g, const Frame &f, const Bound &h, const Frame &t, Vec delta,
                  unsigned mask) {
    if (g.type != mjGEOM_SPHERE) {
        for (int i = 0; i < 3 && mask; ++i) {
            Vec axis = f.axis[i];
            V separation = abs4(dot(delta, axis));
            V extent = splat(g.half[i] + guard) + projection(h, t, axis);
            mask &= ~gt(separation, extent);
        }
    }
    return mask;
}

// A finger box can overlap the cylinder throughout a perfectly clear pull.
// Project the actual convex mesh and cylinder onto a radial separating axis.
// This is one-sided: failure to find separation always goes to MuJoCo.
unsigned radial_clear(const mjModel *m, const Bound &mesh, const Frame &f, const Bound &cyl,
                      const Frame &t) {
    const int id = m->geom_dataid[mesh.geom];
    if (id < 0 || id >= m->nmesh || m->mesh_vertnum[id] <= 0)
        return 0;
    const Vec delta = f.p - t.p;
    const Vec radial = delta - t.axis[2] * dot(delta, t.axis[2]);
    const V length = _mm256_sqrt_pd(dot(radial, radial));
    const Vec n = radial * (splat(1.) / _mm256_max_pd(length, splat(1.e-8)));
    const Vec local = {dot(n, f.axis[0]), dot(n, f.axis[1]), dot(n, f.axis[2])};
    const auto *center = m->geom_aabb + 6 * mesh.geom;
    const auto *v = m->mesh_vert + 3 * m->mesh_vertadr[id];
    V low = splat(INFINITY);
    for (int i = 0; i < m->mesh_vertnum[id]; ++i, v += 3) {
        const Vec d = {splat(v[0] - center[0]), splat(v[1] - center[1]), splat(v[2] - center[2])};
        low = _mm256_min_pd(low, dot(d, local));
    }
    return gt(length, splat(1.e-8)) & gt(dot(n, delta) + low, projection(cyl, t, n) + splat(guard));
}

bool active(const mjModel *m, int i, int j) {
    // Explicit pad-object pairs take precedence over body filters.
    for (int k = 0; k < m->npair; ++k)
        if ((m->pair_geom1[k] == i && m->pair_geom2[k] == j) ||
            (m->pair_geom1[k] == j && m->pair_geom2[k] == i))
            return true;
    if (!(m->geom_contype[i] & m->geom_conaffinity[j]) &&
        !(m->geom_contype[j] & m->geom_conaffinity[i]))
        return false;
    const int a = m->geom_bodyid[i], b = m->geom_bodyid[j];
    const int u = m->body_weldid[a], v = m->body_weldid[b];
    if (u == v)
        return false;
    if (u && v && !(m->opt.disableflags & mjDSBL_FILTERPARENT) &&
        (m->body_weldid[m->body_parentid[u]] == v || m->body_weldid[m->body_parentid[v]] == u))
        return false;
    const int signature = (std::min(a, b) << 16) + std::max(a, b);
    for (int k = 0; k < m->nexclude; ++k)
        if (m->exclude_signature[k] == signature)
            return false;
    return true;
}

// Compare the actual inputs used to construct the local frames, bounds and
// pair list. Model addresses can be recycled and MuJoCo arrays are mutable.
struct Field {
    const void *data;
    size_t bytes;

    template <class T> Field(const T *p, size_t n) : data(p), bytes(n * sizeof(T)) {}
};
} // namespace

struct SimdWorkspace::Impl {
    // Both shelf fixtures fit in 96 geoms. Unsupported sizes use the
    // same scalar checker, with no partial pair lists or truncation.
    static constexpr size_t max_geoms = 96;
    std::array<unsigned char, 32768> snapshot;
    size_t snapshot_bytes = 0;
    bool cached = false, supported = false;
    int carrier, payload, hand_end, hinges_expected;
    bool whole_arm;
    bool arm_body(int b) const { return b >= 2 && b < hand_end; }
    double min_z;
    Frame offset, local[max_bodies];
    int parent[max_bodies], joint[max_bodies];
    std::array<Bound, max_geoms> bounds;
    std::array<Frame, max_geoms> world;
    std::array<Pair, max_geoms *(max_geoms - 1) / 2> pairs;
    size_t pair_count = 0, geom_count = 0;
    size_t pad_end, arm_end, first, last;

    bool changed(const mjModel *m, int red, const int pads[3], const unsigned char *arm) {
        const size_t nb = size_t(m->nbody), ng = size_t(m->ngeom), nj = size_t(m->njnt);
        const size_t dimensions[] = {nb, ng, nj, size_t(m->npair), size_t(m->nexclude)};
        const auto joints = size_t(hinges_expected);
        const Field fields[] = {
            {&hinges_expected, 1},
            {arm, arm ? ng : 0},
            {dimensions, 5},
            {&red, 1},
            {pads, 3},
            {&m->opt.disableflags, 1},
            {m->body_parentid, nb},
            {m->body_weldid, nb},
            {m->body_jntadr, nb},
            {m->body_jntnum, nb},
            {m->body_pos, 3 * size_t(hand_end)},
            {m->body_quat, 4 * size_t(hand_end)},
            {m->jnt_type, nj},
            {m->jnt_qposadr, joints},
            {m->jnt_axis, 3 * joints},
            {m->jnt_pos, 3 * joints},
            {m->qpos0, joints},
            {m->geom_bodyid, ng},
            {m->geom_margin, ng},
            {m->geom_gap, ng},
            {m->geom_type, ng},
            {m->geom_pos, 3 * ng},
            {m->geom_quat, 4 * ng},
            {m->geom_size, 3 * ng},
            {m->geom_aabb, 6 * ng},
            {m->geom_contype, ng},
            {m->geom_conaffinity, ng},
            {m->pair_geom1, size_t(m->npair)},
            {m->pair_geom2, size_t(m->npair)},
            {m->exclude_signature, size_t(m->nexclude)},
        };
        size_t bytes = 0;
        for (auto f : fields)
            bytes += f.bytes;
        if (bytes > snapshot.size()) {
            snapshot_bytes = 0;
            return true; // always rebuild, never trust a partial snapshot
        }
        bool dirty = !cached || snapshot_bytes != bytes;
        snapshot_bytes = bytes;
        auto *p = snapshot.data();
        for (auto f : fields) {
            if (!f.bytes)
                continue;
            if (dirty || std::memcmp(p, f.data, f.bytes)) {
                dirty = true;
                std::memcpy(p, f.data, f.bytes);
            }
            p += f.bytes;
        }
        return dirty;
    }

    void prepare(Chain chain, const mjModel *m, mjData *d, const unsigned char *arm, int red,
                 int link, const double *rel, bool allow_pads, double floor, bool reuse) {
        supported = false;
        whole_arm = chain == Chain::SO101;
        hand_end = whole_arm ? 9 : 22;
        hinges_expected = whole_arm ? 6 : 13;
        if (size_t(m->ngeom) > max_geoms || m->nbody < hand_end || m->nbody > 32767 ||
            m->njnt < hinges_expected || m->nflex || m->nmocap || mjcb_contactfilter ||
            m->opt.ccd_tolerance > 1e-8 || (m->opt.disableflags & mjDSBL_NATIVECCD) ||
            (m->opt.enableflags & (mjENBL_OVERRIDE | mjENBL_SLEEP)))
            return;
        for (int k = 0; k < m->npair; ++k)
            if (m->pair_margin[k] != 0 || m->pair_gap[k] != 0)
                return;
        carrier = link;
        min_z = floor;
        payload = -1;
        if (carrier >= 0) {
            if (carrier >= hand_end || red < 0 || red >= m->ngeom || !rel ||
                std::abs(mju_norm(rel + 3, 4) - 1) > 1e-10)
                return;
            payload = m->geom_bodyid[red];
            if (payload < hand_end || m->body_geomnum[payload] != 1)
                return;
            offset = frame(rel, rel + 3);
        }
        const int pads[] = {mj_name2id(m, mjOBJ_GEOM, "A3"), mj_name2id(m, mjOBJ_GEOM, "B3"),
                            mj_name2id(m, mjOBJ_GEOM, "C3")};
        // Cache only topology, including the caller’s arm and pad roles.
        if (!reuse || changed(m, red, pads, arm)) {
            cached = false;
            if (!build(m, arm, red, pads))
                return;
            cached = reuse;
        }
        first = allow_pads ? pad_end : 0;
        last = carrier >= 0 ? pair_count : arm_end;

        // Use MuJoCo's normalized free-body poses for all static obstacles.
        mj_kinematics(m, d);
        for (size_t k = 0; k < geom_count; ++k) {
            const auto &g = bounds[k];
            if (!arm_body(g.body) && g.body != payload)
                world[g.geom] =
                    compose(frame(d->xpos + 3 * g.body, d->xquat + 4 * g.body), g.local);
        }
        supported = true;
    }

    bool build(const mjModel *m, const unsigned char *arm, int red, const int pads[3]) {
        int hinges = 0;
        for (int b = 0; b < hand_end; ++b) {
            parent[b] = m->body_parentid[b];
            if (std::abs(mju_norm(m->body_quat + 4 * b, 4) - 1) > 1e-12)
                return false;
            local[b] = frame(m->body_pos + 3 * b, m->body_quat + 4 * b);
            int j = joint[b] = m->body_jntadr[b];
            if (j < 0)
                continue;
            if (b < 2 || m->body_jntnum[b] != 1 || j >= hinges_expected || j != hinges++ ||
                m->jnt_type[j] != mjJNT_HINGE || m->jnt_qposadr[j] != j ||
                m->jnt_axis[3 * j + 2] != 1 || m->jnt_axis[3 * j] != 0 ||
                m->jnt_axis[3 * j + 1] != 0 || mju_norm3(m->jnt_pos + 3 * j) != 0 ||
                m->qpos0[j] != 0)
                return false;
        }
        if (hinges != hinges_expected)
            return false;
        for (int b = hand_end; b < m->nbody; ++b) {
            int j = m->body_jntadr[b];
            if (j < 0 && m->body_parentid[b] == 0 && !m->body_jntnum[b])
                continue; // fixed shelf, base collision body or camera target
            if (m->body_parentid[b] != 0 || j < 0 || m->body_jntnum[b] != 1 ||
                m->jnt_type[j] != mjJNT_FREE)
                return false;
        }
        geom_count = size_t(m->ngeom);
        for (int i = 0; i < m->ngeom; ++i) {
            const int b = m->geom_bodyid[i];
            if (arm && bool(arm[i]) != arm_body(b))
                return false;
            if (m->geom_margin[i] != 0 || m->geom_gap[i] != 0)
                return false;
            int type = m->geom_type[i];
            if (type != mjGEOM_MESH && type != mjGEOM_BOX && type != mjGEOM_SPHERE &&
                type != mjGEOM_CYLINDER && type != mjGEOM_CAPSULE && type != mjGEOM_PLANE)
                return false;
            if (std::abs(mju_norm(m->geom_quat + 4 * i, 4) - 1) > 1e-12)
                return false;
            Frame f = frame(m->geom_pos + 3 * i, m->geom_quat + 4 * i);
            const double *size = m->geom_size + 3 * i;
            if (type == mjGEOM_MESH) {
                const double *box = m->geom_aabb + 6 * i;
                f.p = f.p + rotate(f, broadcast(box));
                size = box + 3;
            }
            double radius = type == mjGEOM_SPHERE ? size[0] : mju_norm3(size);
            if (type == mjGEOM_PLANE) {
                if (b != 0)
                    return false;
                radius = INFINITY; // always reach the signed half-space test
            }
            if (type == mjGEOM_CAPSULE)
                bounds[size_t(i)] = {size_t(i),
                                     b,
                                     type,
                                     f,
                                     size[0] + size[1],
                                     {size[0], size[0], size[1] + size[0]}};
            else if (type == mjGEOM_CYLINDER)
                bounds[size_t(i)] = {size_t(i), b, type, f, radius, {size[0], size[0], size[1]}};
            else
                bounds[size_t(i)] = {size_t(i), b, type, f, radius, {size[0], size[1], size[2]}};
            world[size_t(i)] = f;
        }

        // Partition once: optional pad contacts, always-tested arm pairs,
        // then target vs. stationary obstacles (only for a carried target).
        pair_count = 0;
        for (int i = 0; i < m->ngeom; ++i)
            for (int j = i + 1; j < m->ngeom; ++j) {
                if (!arm_body(bounds[size_t(i)].body) && !arm_body(bounds[size_t(j)].body) &&
                    i != red && j != red)
                    continue;
                if (!active(m, i, j))
                    continue;
                double r = bounds[size_t(i)].radius + bounds[size_t(j)].radius + guard;
                pairs[pair_count++] = {unsigned(i), unsigned(j), r * r};
            }
        auto end = std::partition(pairs.begin(), pairs.begin() + pair_count, [&](const Pair &p) {
            return arm_body(bounds[p.a].body) || arm_body(bounds[p.b].body);
        });
        auto middle = std::partition(pairs.begin(), end, [&](const Pair &p) {
            if (red < 0 || (p.a != unsigned(red) && p.b != unsigned(red)))
                return false;
            int other = static_cast<int>(p.a == unsigned(red) ? p.b : p.a);
            if (whole_arm)
                return true;
            return arm ? arm[other] == 2 : other == pads[0] || other == pads[1] || other == pads[2];
        });
        pad_end = size_t(middle - pairs.begin());
        arm_end = size_t(end - pairs.begin());
        return true;
    }

    unsigned clear(const mjModel *model, const double q[4][13]) {
        if (!supported)
            return 0;
        Frame body[max_bodies];
        body[0] = local[0];
        unsigned mask = 15;
        for (int b = 1; b < hand_end; ++b) {
            body[b] = compose(body[parent[b]], local[b]);
            int j = joint[b];
            if (j < 0)
                continue;
            V angle = _mm256_setr_pd(q[0][j], q[1][j], q[2][j], q[3][j]);
            mask &= gt(splat(3.2), abs4(angle));
            hinge(body[b], angle);
        }
        Frame attached;
        if (carrier >= 0) {
            attached = compose(body[carrier], offset);
            // z dot world-up = 1 - 2*(qx^2+qy^2). Leave both thresholds
            // to the scalar checker in a numerical neighborhood of the limit.
            mask &= gt(attached.axis[2].z, splat(.9396926207859084 + 1e-8));
            mask &= gt(attached.p.z, splat(min_z + 1e-8));
        }
        for (size_t k = 0; k < geom_count; ++k) {
            const auto &g = bounds[k];
            if (g.body == payload)
                world[g.geom] = compose(attached, g.local);
            else if (g.body >= 2 && g.body < hand_end) {
                auto &f = body[g.body];
                if (g.type == mjGEOM_SPHERE)
                    world[g.geom].p = f.p + rotate(f, g.local.p);
                else
                    world[g.geom] = compose(f, g.local);
            }
        }
        for (size_t i = first; i < last; ++i) {
            const auto &p = pairs[i];
            auto &a = world[p.a], &b = world[p.b];
            Vec delta = a.p - b.p;
            unsigned possible = mask & ~gt(dot(delta, delta), splat(p.distance2));
            if (!possible)
                continue;
            // An infinite plane needs a signed half-space test. A capsule
            // uses its enclosing box in both projection directions.
            const auto &ga = bounds[p.a], &gb = bounds[p.b];
            if (ga.type == mjGEOM_PLANE || gb.type == mjGEOM_PLANE) {
                const bool floor = ga.type == mjGEOM_PLANE;
                const auto &plane = floor ? a : b;
                const auto &object = floor ? b : a;
                const auto &shape = floor ? gb : ga;
                const Vec normal = plane.axis[2];
                mask &= gt(dot(object.p - plane.p, normal),
                           projection(shape, object, normal) + splat(guard));
                continue;
            }
            auto &g = bounds[p.a], &h = bounds[p.b];
            possible = separate(g, a, h, b, delta, possible);
            possible = separate(h, b, g, a, delta, possible);
            if (possible && g.type == mjGEOM_MESH && h.type == mjGEOM_CYLINDER)
                possible &= ~radial_clear(model, g, a, h, b);
            if (possible && h.type == mjGEOM_MESH && g.type == mjGEOM_CYLINDER)
                possible &= ~radial_clear(model, h, b, g, a);
            mask &= ~possible;
            if (!mask)
                break;
        }
        return mask;
    }
};

SimdWorkspace::SimdWorkspace() : owned(std::make_unique<Impl>()), impl(*owned) {}
SimdWorkspace::SimdWorkspace(Impl &storage) : impl(storage) {}
SimdWorkspace &SimdWorkspace::routes() {
    static thread_local Impl storage;
    static thread_local SimdWorkspace work(storage);
    return work;
}
SimdWorkspace &SimdWorkspace::dense() {
    static thread_local Impl storage;
    static thread_local SimdWorkspace work(storage);
    return work;
}
SimdWorkspace::~SimdWorkspace() = default;

Simd::Simd(Chain chain, const mjModel *m, mjData *d, const unsigned char *arm, int red, int carrier,
           const double *offset, bool allow_pads, double min_z, SimdWorkspace *workspace)
    : owned(workspace ? nullptr : std::make_unique<SimdWorkspace::Impl>()),
      impl(workspace ? workspace->impl : *owned), model(m) {
    impl.prepare(chain, m, d, arm, red, carrier, offset, allow_pads, min_z, workspace != nullptr);
}
Simd::~Simd() = default;
namespace {
thread_local std::size_t lanes = 0, certified = 0;
}
unsigned Simd::clear(const double q[4][13]) {
    const unsigned mask = impl.clear(model, q);
    lanes += 4;
    certified += static_cast<unsigned>(__builtin_popcount(mask));
    return mask;
}
// Diagnostic counts include padded lanes, not VAMP decisions or simulation
// calls.
extern "C" void shelf_simd_stats_v1(std::size_t *out) noexcept {
    out[0] = lanes;
    out[1] = certified;
}
} // namespace shelf
