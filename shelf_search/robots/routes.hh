#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <vamp/planning/rrtc.hh>

// Shared single-goal, static-domain variant of VAMP RRT-Connect. Use the
// pinned validators, distance and nearest-neighbor index. The stock solver
// remains available for differential checks and other planner settings.
namespace shelf::routes {
namespace vp = vamp::planning;
constexpr std::size_t capacity = 4096, width = vamp::FloatVectorWidth;
using World = vamp::collision::Environment<vamp::FloatVector<width>>;

template <typename Robot> struct Sampler final : vamp::rng::RNG<Robot> {
    unsigned seed;
    std::mt19937 gen;
    const double *limits;
    const float *a, *b;
    Sampler(unsigned initial, const double *lim, const float *start, const float *goal)
        : seed(initial), gen(initial), limits(lim), a(start), b(goal) {}
    void reset() noexcept override { gen.seed(seed); }
    typename Robot::Configuration next() noexcept override {
        std::uniform_real_distribution<float> u(0, 1);
        float t = u(gen), spread = u(gen);
        typename Robot::ConfigurationBuffer q{};
        for (std::size_t i = 0; i < Robot::dimension; ++i) {
            float lo = static_cast<float>(limits[2 * i]),
                  hi = static_cast<float>(limits[2 * i + 1]);
            float center = (1 - t) * a[i] + t * b[i];
            if (spread < 0.8f) {
                float delta = spread < 0.5f ? .17f : .50f;
                lo = std::max(lo, center - delta);
                hi = std::min(hi, center + delta);
            }
            q[i] = lo + (hi - lo) * u(gen);
        }
        return typename Robot::Configuration(q.data());
    }
};

// Before the first split KDTreeBatch searches its sole leaf in insertion
// order, keeping the first minimum. At the split, reconstruct the exact index
// by inserting that prefix in order. Larger trees use Nigh's own allocations.
template <std::size_t N> class Tree {
    static constexpr std::size_t batch = 128;
    using Node = vp::NNNode<N>;
    std::array<Node, batch> leaf;
    vp::NN<N, batch> index;

  public:
    std::size_t size = 0;
    void insert(Node node) {
        if (size < batch) {
            leaf[size] = node;
        } else {
            if (size == batch)
                for (const auto &entry : leaf)
                    index.insert(entry);
            index.insert(node);
        }
        ++size;
    }
    auto nearest(float *point) const {
        const vp::NNFloatArray<N> key{point};
        if (size > batch)
            return index.nearest(key);
        auto best = leaf[0];
        float distance = vp::Space<N>::distance(best.array, key);
        for (std::size_t i = 1; i < size; ++i) {
            float candidate = vp::Space<N>::distance(leaf[i].array, key);
            if (candidate < distance) {
                distance = candidate;
                best = leaf[i];
            }
        }
        return std::make_optional(std::make_pair(best, distance));
    }
};

template <typename Robot, std::size_t resolution> struct Solver {
    static constexpr std::size_t N = Robot::dimension;
    using Q = typename Robot::Configuration;
    using Buffer = typename Robot::ConfigurationBuffer;
    const World &world;
    const vp::RRTCSettings &settings;
    const int &checks;
    const bool &mismatch;
    float *out;
    int *info;
    int error;

    template <typename Get> int finish(std::size_t iterations, std::size_t count, Get at) const {
        if (mismatch)
            return 5;
        if (iterations > std::numeric_limits<int>::max() || count > capacity)
            return error;
        info[1] = static_cast<int>(iterations);
        info[2] = checks;
        if (!count)
            return 3;
        info[5] = static_cast<int>(count);
        // Revalidate in execution order, even for a two-point route.
        for (std::size_t i = 0;;) {
            const auto row = at(i).to_array();
            std::copy_n(row.data(), N, out + N * static_cast<std::size_t>(info[0]++));
            if (i + 1 == count)
                break;
            auto j = std::min(i + 16, count - 1);
            while (j > i && !vp::validate_motion<Robot, width, resolution>(at(i), at(j), world))
                --j;
            if (mismatch)
                return 5;
            if (j == i)
                return 4;
            i = j;
        }
        info[2] = checks;
        return 0;
    }

    struct Workspace {
        std::array<Buffer, capacity> points;
        std::array<std::size_t, capacity> parent, path;
    };

    int connect(const Q &start, const Q &goal, Sampler<Robot> &sampler) const {
        // Only storage survives a call. All index nodes, counters, seeds and
        // model-dependent data belong to this query.
        static thread_local auto storage = std::make_unique<Workspace>();
        auto &w = *storage;
        Tree<N> from_start, from_goal;
        auto *active = &from_goal, *other = &from_start;
        std::size_t used = 0, count = 0, iterations = 0;
        auto append = [&](Tree<N> &tree, const Q &q, std::size_t parent) {
            auto *point = w.points[used].data();
            q.to_array(point);
            tree.insert({used, {point}});
            w.parent[used++] = parent;
            return point;
        };
        append(from_start, start, 0);
        append(from_goal, goal, 1);
        auto extend = [&](const Q &q, const Q &delta, float d) {
            return vp::validate_vector<Robot, width, resolution>(q, delta, d, world);
        };
        const float range = settings.range;
        while (iterations++ < settings.max_iterations && used < capacity) {
            const auto a = static_cast<float>(active->size), b = static_cast<float>(other->size);
            if (!settings.balance || std::abs(a - b) / a < settings.tree_ratio)
                std::swap(active, other);
            const Q sample = sampler.next();
            Buffer key;
            sample.to_array(key.data());
            auto near = active->nearest(key.data());
            if (!near)
                continue;
            const Q source = near->first.as_vector();
            const float distance = near->second;
            const auto delta = sample - source;
            const bool reached = distance < range;
            const auto step = reached ? delta : delta * (range / distance);
            if (!extend(source, step, reached ? distance : range))
                continue;

            auto tip = source + step;
            auto across = other->nearest(append(*active, tip, near->first.index));
            if (!across)
                continue;
            const auto parts = static_cast<std::size_t>(std::ceil(across->second / range));
            const auto divisor = static_cast<float>(parts);
            const auto stride = (across->first.as_vector() - tip) * (1.0f / divisor);
            const auto length = across->second / divisor;
            std::size_t part = 0;
            // VAMP validates before testing the sample cap. Preserve that
            // final check even when there is no room to insert another node.
            while (part < parts && extend(tip, stride, length) && used < capacity) {
                tip = tip + stride;
                append(*active, tip, used - 1);
                ++part;
            }
            if (part != parts)
                continue;
            std::size_t node = used - 1;
            w.path[count++] = node;
            while (node != w.parent[node]) {
                node = w.parent[node];
                w.path[count++] = node;
            }
            std::reverse(w.path.begin(), w.path.begin() + count);
            // The interpolated tip stands in for the other tree's nearest
            // node. Its parent is the next waypoint.
            node = across->first.index;
            while (node != w.parent[node]) {
                node = w.parent[node];
                w.path[count++] = node;
            }
            if (active == &from_goal)
                std::reverse(w.path.begin(), w.path.begin() + count);
            break;
        }
        return finish(iterations, count,
                      [&](std::size_t i) { return Q(w.points[w.path[i]].data()); });
    }

    int solve(const float *start, const float *goal, unsigned seed, const double *limits,
              bool nested) const {
        Buffer a{}, b{};
        std::copy_n(start, N, a.data());
        std::copy_n(goal, N, b.data());
        const Q first(a.data()), last(b.data());
        const auto *reference = std::getenv("SHELF_VAMP_REFERENCE");
        // A nested call must leave the outer thread-local tree intact.
        if (nested || (reference && std::strcmp(reference, "1") == 0) || settings.dynamic_domain ||
            !settings.start_tree_first || settings.max_samples != capacity) {
            auto rng = std::make_shared<Sampler<Robot>>(seed, limits, start, goal);
            using Planner = vp::RRTC<Robot, width, resolution>;
            auto result = Planner::solve(first, last, world, settings, rng);
            return finish(result.iterations, result.path.size(),
                          [&](std::size_t i) { return result.path[i]; });
        }
        if (vp::validate_motion<Robot, width, resolution>(first, last, world))
            return finish(0, 2, [&](std::size_t i) { return i ? last : first; });
        Sampler<Robot> sampler(seed, limits, start, goal);
        return connect(first, last, sampler);
    }
};
} // namespace shelf::routes
