#pragma once

#include <memory>
#include <mujoco/mujoco.h>

namespace shelf {
// Exclusive scratch storage for successive queries. Owns only copied values,
// never the caller's model, data or attachment buffers.
enum class Chain { IIWA, SO101 };
class SimdWorkspace {
    friend class Simd;
    struct Impl;
    std::unique_ptr<Impl> owned;
    Impl &impl;
    explicit SimdWorkspace(Impl &storage);

  public:
    SimdWorkspace();
    ~SimdWorkspace();
    // One workspace per thread and query type. Reentrant callers use an
    // independent Simd instance to protect the active query.
    static SimdWorkspace &routes();
    static SimdWorkspace &dense();
};

// Freeze non-arm objects from d->qpos at construction. The caller checks static
// contacts and joint limits. Set carrier = -1 for a stationary target. With
// allow_pads, ignore only intentional payload contacts for the chosen gripper.
class Simd {
    std::unique_ptr<SimdWorkspace::Impl> owned;
    SimdWorkspace::Impl &impl;
    const mjModel *model;

  public:
    Simd(Chain chain, const mjModel *m, mjData *d, const unsigned char *arm, int red, int carrier,
         const double *offset, bool allow_pads, double min_z, SimdWorkspace *workspace = nullptr);
    ~Simd();

    // One bit per row, low bit first. A zero bit requires an exact check,
    // including all lanes for unsupported models. Supply four initialized rows.
    unsigned clear(const double q[4][13]);
};
} // namespace shelf
