// Batched version of motion.segment and model.ik. Preserve product rounding
// (-ffp-contract=off) and separate sin/cos calls (-fno-builtin-sin and
// -fno-builtin-cos). Combined sincos can change a command by one ulp.
#include <algorithm>
#include <cmath>
#include <cstddef>

namespace {
void rotate_y(double angle, double *matrix) {
    const double c = std::cos(angle), s = std::sin(angle);
    const double values[9] = {c, 0, s, 0, 1, 0, -s, 0, c};
    std::copy_n(values, 9, matrix);
}

void rotate_z(double angle, double *matrix) {
    const double c = std::cos(angle), s = std::sin(angle);
    const double values[9] = {c, -s, 0, s, c, 0, 0, 0, 1};
    std::copy_n(values, 9, matrix);
}
} // namespace

// Each input pair contains two (x, y, z, roll, aperture) poses. Output positions
// are relative to the shoulder, accounting for the horizontal palm offset.
extern "C" void iiwa_trajectory_v1(std::size_t phases, const std::size_t *counts,
                                   const double *pairs, bool linear, double offset, double *poses) {
    for (std::size_t phase = 0; phase < phases; ++phase, pairs += 10) {
        const auto count = counts[phase];
        const double step = count > 1 ? 1.0 / static_cast<double>(count - 1) : 0.0;
        for (std::size_t i = 0; i < count; ++i, poses += 5) {
            // np.linspace explicitly writes the last endpoint for count > 1.
            const double t = i && i + 1 == count ? 1.0 : static_cast<double>(i) * step;
            const double f = linear ? t : t * t * (3.0 - 2.0 * t);
            for (int j = 0; j < 5; ++j)
                poses[j] = pairs[j] * (1.0 - f) + pairs[5 + j] * f;
            poses[0] = poses[0] - offset - 0.081;
            poses[2] -= 0.36;
        }
    }
}

// Return the reachable prefix. An earlier wrist or joint-limit failure must
// still take precedence over the first unreachable position.
extern "C" std::size_t iiwa_arm_v1(std::size_t count, const double *poses, const double *radii,
                                   double *rotations, double *rows) {
    for (std::size_t i = 0; i < count; ++i, poses += 5, rows += 8) {
        const double r = radii[i], dz = poses[2];
        const double c = (r * r + dz * dz - 0.42 * 0.42 - 0.4 * 0.4) / (0.84 * 0.4);
        if (std::abs(c) > 1.0)
            return i;
        const double yaw = std::atan2(poses[1], poses[0]);
        const double elbow = std::acos(c);
        const double shoulder =
            std::atan2(r, dz) - std::atan2(0.4 * std::sin(elbow), 0.42 + 0.4 * std::cos(elbow));
        rows[0] = yaw;
        rows[1] = shoulder;
        rows[2] = 0;
        rows[3] = -elbow;
        rows[7] = poses[4];
        rotate_y(-shoulder - elbow, rotations + 9 * i);
        rotate_z(-yaw, rotations + 9 * (count + i));
        rotate_z(poses[3], rotations + 9 * (2 * count + i));
    }
    return count;
}

extern "C" bool iiwa_wrist_v1(std::size_t count, const double *rotation, const double *limits,
                              double *rows) {
    for (std::size_t i = 0; i < count; ++i, rows += 8, rotation += 9) {
        rows[4] = std::atan2(-rotation[5], -rotation[2]);
        rows[5] = -std::acos(std::clamp(rotation[8], -1.0, 1.0));
        rows[6] = std::atan2(-rotation[7], rotation[6]);
        for (int j = 0; j < 7; ++j)
            if (std::abs(rows[j]) > limits[j])
                return false;
    }
    return true;
}

// Pack the 100 Hz rows for dense checking at 2 ms. Keep this with the
// interpolator so multiply and add are rounded separately.
extern "C" std::size_t iiwa_pack_v1(const double *rows, std::size_t count, bool clamp,
                                    double aperture, double *out) noexcept {
    std::size_t written = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const auto *a = rows + (i ? i - 1 : 0) * 8;
        const auto *b = rows + i * 8;
        if (i && std::equal(a, a + 8, b))
            continue;
        const int steps = i ? 5 : 1;
        for (int k = 1; k <= steps; ++k, out += 13) {
            for (int j = 0; j < 8; ++j)
                out[j] = i ? a[j] + (b[j] - a[j]) * k / 5 : b[j];
            if (clamp && out[7] >= aperture)
                out[7] = aperture;
            for (int j = 8; j < 13; ++j)
                out[j] = j % 2 ? out[7] : -out[7];
            ++written;
        }
    }
    return written;
}
