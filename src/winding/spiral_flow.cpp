// CPU inference for Villa's bspline_cylindrical flow. MIT; see LICENSE.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

struct Lattice {
    const float *values;           // [stage, channel, z, packed angle]
    const int64_t *offset;         // cumulative angles per ring
    int64_t depth, rings;
};

namespace {
constexpr float tau = 6.2831853071795864769f;
using Vec = std::array<float, 3>;
using Weights = std::array<float, 4>;

Weights cubic(float u) {
    const float v = 1 - u, u2 = u * u, u3 = u2 * u;
    return {v * v * v / 6, (3 * u3 - 6 * u2 + 4) / 6,
            (-3 * u3 + 3 * u2 + 3 * u + 1) / 6, u3 / 6};
}

// No [channel, z tap, angular tap, radial tap, point] tensor. Each ring
// has its own periodic angular grid; z and radius replicate at the border.
Vec sample(const Lattice &grid, int stage, float z, float r, float angle) {
    const auto width = grid.offset[grid.rings], channel = grid.depth * width;
    const auto *data = grid.values + 3 * stage * channel;
    const float iz = z * (grid.depth - 1), ir = r * (grid.rings - 1);
    const int64_t z0 = int64_t(iz), r0 = int64_t(ir);
    const auto wz = cubic(iz - z0), wr = cubic(ir - r0);
    Vec sum{};
    for (int j = 0; j < 4; ++j) {
        const auto row = std::min(r0 + j - 1, grid.rings - 1);
        if (row <= 0) continue;  // axis is pinned to zero, even for nonzero saved logits
        const auto start = grid.offset[row], count = grid.offset[row + 1] - start;
        const float ip = angle * (count / tau);
        const auto p0 = int64_t(ip);
        const auto wp = cubic(ip - p0);
        const auto first = (p0 + count - 1) % count;
        int64_t p[4] = {first, first + 1, first + 2, first + 3};
        if (p[3] >= count)
            for (int l = 1; l < 4; ++l) p[l] %= count;
        for (int k = 0; k < 4; ++k) {
            const auto slice = std::clamp<int64_t>(z0 + k - 1, 0, grid.depth - 1);
            const auto *base = data + slice * width + start;
            const float weight = wz[k] * wr[j];
            for (int c = 0; c < 3; ++c) {
                const auto *v = base + c * channel;
                const float a = v[p[0]] * wp[0] + v[p[1]] * wp[1];
                const float b = v[p[2]] * wp[2] + v[p[3]] * wp[3];
                sum[c] += weight * (a + b);
            }
        }
    }
    return sum;
}

Vec velocity(const Lattice *grids, int stage, Vec point) {
    const float z = std::clamp((2 * point[0] - 1 + 1) * .5f, 0.f, 1.f);
    const float y = point[1] * 2 - 1, x = point[2] * 2 - 1;
    constexpr float eps = std::numeric_limits<float>::epsilon();
    if (std::abs(y) <= eps && std::abs(x) <= eps) return {};
    const float radius = std::min(std::sqrt(y * y + x * x), 1.f);
    const float phi = std::atan2(y, x), angle = phi < 0 ? phi + tau : phi;
    if (!std::isfinite(z + radius + angle)) return {NAN, NAN, NAN};
    const float s = std::sin(phi), c = std::cos(phi);
    auto cartesian = [&](const Lattice &grid) {
        const auto [dz, dr, dp] = sample(grid, stage, z, radius, angle);
        return Vec{dz, dr * s + dp * c, dr * c - dp * s};
    };
    Vec v = cartesian(grids[0]), w = cartesian(grids[1]);
    for (int d = 0; d < 3; ++d) v[d] += w[d];
    return v;
}

Vec move(Vec y, Vec v, float h) {
    for (int d = 0; d < 3; ++d) y[d] += h * v[d];
    return y;
}
}  // namespace

extern "C" int integrate(const Lattice *grids, int stages, int steps, float h,
                         int reverse, int64_t n, const float *src, float *dst) {
    for (int64_t i = 0; i < n; ++i) {
        Vec y{src[3 * i], src[3 * i + 1], src[3 * i + 2]};
        for (int j = 0; j < stages; ++j) {
            const int stage = reverse ? stages - j - 1 : j;
            for (int step = 0; step < steps; ++step) {
                const auto a = velocity(grids, stage, y);
                const auto b = velocity(grids, stage, move(y, a, h * .5f));
                const auto c = velocity(grids, stage, move(y, b, h * .5f));
                const auto d = velocity(grids, stage, move(y, c, h));
                for (int k = 0; k < 3; ++k)
                    y[k] += h / 6 * (a[k] + 2 * b[k] + 2 * c[k] + d[k]);
            }
        }
        for (int k = 0; k < 3; ++k) {
            if (!std::isfinite(y[k])) return 1;
            dst[3 * i + k] = y[k];
        }
    }
    return 0;
}
