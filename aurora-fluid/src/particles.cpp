#include "particles.hpp"

#include <algorithm>
#include <cmath>

namespace aurora {
namespace {

constexpr std::uint32_t hash32(std::uint32_t x) noexcept {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

inline float rand01(std::uint32_t& s) noexcept {
    s = hash32(s + 0x9E3779B9U);
    return float(s >> 8) * (1.0f / 16777216.0f);
}

inline std::uint8_t add_sat(std::uint8_t a, float b) noexcept {
    const int v = int(a) + int(b);
    return std::uint8_t(v > 255 ? 255 : v);
}

}  // namespace

void Particles::resize(int count, const Fluid& fluid) {
    for (auto* v : {&x_, &y_, &age_, &life_, &speed_}) v->assign(std::size_t(std::max(0, count)), 0.0f);
    for (int i = 0; i < count; ++i) {
        std::uint32_t s = hash32(std::uint32_t(i) * 9781U + 0x1234567U);
        respawn(i, fluid, s);
        age_[i] = rand01(s) * life_[i];  // desynchronise lifetimes
    }
}

void Particles::respawn(int i, const Fluid& fluid, std::uint32_t& rng) {
    const float w = float(fluid.width()), h = float(fluid.height());
    float x = 1.0f, y = 1.0f;
    for (int tries = 0; tries < 8; ++tries) {
        x = 1.0f + rand01(rng) * (w - 1.0f);
        y = 1.0f + rand01(rng) * (h - 1.0f);
        if (!fluid.solid_at(x, y)) break;
    }
    x_[i] = x;
    y_[i] = y;
    age_[i] = 0.0f;
    life_[i] = 1.5f + rand01(rng) * 4.5f;
    speed_[i] = 0.0f;
}

void Particles::update(const Fluid& fluid, float dt, ThreadPool& pool) {
    ++frame_;
    const int n = count();
    constexpr int kChunk = 2048;
    const int chunks = (n + kChunk - 1) / kChunk;
    const std::uint32_t frame_salt = frame_ * 0x9E3779B9U;

    pool.parallel_for(
        0, chunks,
        [&](int c) {
            const int b = c * kChunk, e = std::min(n, b + kChunk);
            for (int i = b; i < e; ++i) {
                float x = x_[i], y = y_[i];
                float u1, v1, u2, v2;
                fluid.velocity_at(x, y, u1, v1);
                fluid.velocity_at(x + 0.5f * dt * u1, y + 0.5f * dt * v1, u2, v2);
                x += dt * u2;
                y += dt * v2;
                age_[i] += dt;
                speed_[i] = std::sqrt(u2 * u2 + v2 * v2);
                if (age_[i] > life_[i] || fluid.solid_at(x, y)) {
                    std::uint32_t s = hash32(std::uint32_t(i) ^ frame_salt);
                    respawn(i, fluid, s);
                } else {
                    x_[i] = x;
                    y_[i] = y;
                }
            }
        },
        1);
}

void Particles::draw(Rgba8* image, int w, int h, float cell_px, const Palette& pal, float intensity) const {
    const int n = count();
    for (int i = 0; i < n; ++i) {
        const int px = int((x_[i] - 0.5f) * cell_px);
        const int py = int((y_[i] - 0.5f) * cell_px);
        if (px < 0 || py < 0 || px >= w || py >= h) continue;

        const float sn = std::min(1.0f, speed_[i] * (1.0f / 160.0f));
        const float env = std::min(1.0f, age_[i] * 3.0f) * std::min(1.0f, (life_[i] - age_[i]) * 3.0f);
        const float b = (0.04f + sn) * env * intensity * 255.0f;
        if (b < 1.0f) continue;
        const Color3 c = pal.sample(0.15f + 0.85f * sn);

        Rgba8& o = image[std::size_t(py) * std::size_t(w) + std::size_t(px)];
        o.r = add_sat(o.r, c.r * b);
        o.g = add_sat(o.g, c.g * b);
        o.b = add_sat(o.b, c.b * b);
    }
}

}  // namespace aurora
