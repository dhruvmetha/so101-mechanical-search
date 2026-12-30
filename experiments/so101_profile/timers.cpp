// Profile only the direct calls made by the robot shared library. MuJoCo's
// internal calls and Python's separate replay are outside this linker wrap.
#include <chrono>
#include <cstdint>
#include <mujoco/mujoco.h>

namespace {
using Clock = std::chrono::steady_clock;
struct Counter {
    std::uint64_t calls = 0;
    std::uint64_t nanoseconds = 0;

    template <typename Fn> void measure(Fn fn, const mjModel *m, mjData *d) {
        const auto start = Clock::now();
        fn(m, d);
        const auto elapsed = Clock::now() - start;
        nanoseconds += std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
        ++calls;
    }
};
thread_local Counter physics, poses, collisions;
} // namespace

extern "C" {
void __real_mj_step(const mjModel *, mjData *);
void __real_mj_fwdKinematics(const mjModel *, mjData *);
void __real_mj_collision(const mjModel *, mjData *);

void __wrap_mj_step(const mjModel *m, mjData *d) {
    physics.measure(__real_mj_step, m, d);
}
void __wrap_mj_fwdKinematics(const mjModel *m, mjData *d) {
    poses.measure(__real_mj_fwdKinematics, m, d);
}
void __wrap_mj_collision(const mjModel *m, mjData *d) {
    collisions.measure(__real_mj_collision, m, d);
}

void shelf_read_timers(Counter *out) {
    out[0] = physics;
    out[1] = poses;
    out[2] = collisions;
    physics = poses = collisions = {};
}
}
