#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace aurora {

struct Rgba8 {
    std::uint8_t r, g, b, a;
};

struct Color3 {
    float r = 0.0f, g = 0.0f, b = 0.0f;

    constexpr Color3 operator*(float s) const noexcept { return {r * s, g * s, b * s}; }
    constexpr Color3 operator+(const Color3& o) const noexcept { return {r + o.r, g + o.g, b + o.b}; }
    constexpr Color3& operator+=(const Color3& o) noexcept { r += o.r; g += o.g; b += o.b; return *this; }
};

constexpr Color3 lerp(const Color3& a, const Color3& b, float t) noexcept {
    return {a.r + (b.r - a.r) * t, a.g + (b.g - a.g) * t, a.b + (b.b - a.b) * t};
}

inline std::uint8_t to_u8(float v) noexcept {
    v = std::clamp(v, 0.0f, 1.0f);
    return static_cast<std::uint8_t>(v * 255.0f + 0.5f);
}

inline Color3 hsv(float h, float s, float v) noexcept {
    h -= std::floor(h);
    const float r = std::clamp(std::fabs(h * 6.0f - 3.0f) - 1.0f, 0.0f, 1.0f);
    const float g = std::clamp(2.0f - std::fabs(h * 6.0f - 2.0f), 0.0f, 1.0f);
    const float b = std::clamp(2.0f - std::fabs(h * 6.0f - 4.0f), 0.0f, 1.0f);
    return lerp(Color3{1.0f, 1.0f, 1.0f}, Color3{r, g, b}, s) * v;
}

struct Palette {
    const char* name;
    std::array<Color3, 4> stops;

    // t in [0,1], clamped, through the 4 stops.
    [[nodiscard]] Color3 sample(float t) const noexcept {
        t = std::clamp(t, 0.0f, 1.0f) * 3.0f;
        const int i = std::min(int(t), 2);
        return lerp(stops[i], stops[i + 1], t - float(i));
    }

    // Wraps around: stop 3 blends back into stop 0.
    [[nodiscard]] Color3 cyclic(float t) const noexcept {
        t = (t - std::floor(t)) * 4.0f;
        const int i = std::min(int(t), 3);
        return lerp(stops[i], stops[(i + 1) & 3], t - float(i));
    }
};

inline const std::array<Palette, 4>& palettes() {
    static const std::array<Palette, 4> p{
        Palette{"Aurora", {Color3{0.05f, 0.95f, 0.60f}, Color3{0.10f, 0.55f, 1.00f},
                           Color3{0.70f, 0.20f, 1.00f}, Color3{1.00f, 0.30f, 0.60f}}},
        Palette{"Ember", {Color3{1.00f, 0.15f, 0.03f}, Color3{1.00f, 0.45f, 0.05f},
                          Color3{1.00f, 0.80f, 0.25f}, Color3{0.90f, 0.10f, 0.25f}}},
        Palette{"Glacier", {Color3{0.10f, 0.30f, 1.00f}, Color3{0.15f, 0.75f, 1.00f},
                            Color3{0.75f, 0.95f, 1.00f}, Color3{0.45f, 0.40f, 1.00f}}},
        Palette{"Neon", {Color3{1.00f, 0.10f, 0.45f}, Color3{1.00f, 0.85f, 0.10f},
                         Color3{0.10f, 1.00f, 0.55f}, Color3{0.20f, 0.40f, 1.00f}}},
    };
    return p;
}

}  // namespace aurora
