#pragma once
// 2D incompressible fluid on a staggered MAC grid ("Stable Fluids", Stam 1999;
// Harlow & Welch 1965 grid layout) with vorticity confinement, RK2
// semi-Lagrangian velocity advection, MacCormack dye advection and a
// red-black SOR pressure solve.
//
// Layout (k = idx(i, j), cells i in [1, W], j in [1, H] are interior and a
// one-cell border ring is permanently solid):
//   scalars (dye, pressure)  live at the cell centre      (i,       j)
//   u_[k]                    lives on the left face        (i - 0.5, j)
//   v_[k]                    lives on the top face         (i,       j - 0.5)
// A face is open only if both cells it separates are fluid; closed faces
// carry zero velocity, which gives exact no-flux walls and an exactly
// divergence-free projection (no checkerboard modes).

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

#include "thread_pool.hpp"

namespace aurora {

struct FluidParams {
    float vorticity = 20.0f;             // confinement strength (cells/s)
    float velocity_dissipation = 0.10f;  // 1/s
    float dye_dissipation = 0.30f;       // 1/s
    int pressure_iterations = 40;
    float sor_omega = 1.7f;
    bool maccormack = true;  // dye advection scheme
};

class Fluid {
public:
    Fluid(int width, int height, ThreadPool& pool);

    void step(float dt);
    void clear();

    // Gaussian brush: pulls velocity toward (target_u, target_v) by `strength`
    // and adds dye (r, g, b). Positions are in grid units (cell centres).
    void splat(float x, float y, float target_u, float target_v, float r, float g, float b,
               float radius, float strength);
    void swirl(float x, float y, float speed, float radius);
    void paint_solid(float x, float y, float radius, bool make_solid);
    void clear_solids();  // remove all user-drawn walls (keeps the border)

    [[nodiscard]] int width() const noexcept { return W_; }
    [[nodiscard]] int height() const noexcept { return H_; }
    [[nodiscard]] int idx(int i, int j) const noexcept { return i + j * stride_; }

    // Bilinear sample of a cell-centred field.
    [[nodiscard]] float sample(const float* f, float x, float y) const noexcept {
        clamp_pos(x, y);
        return bilerp(f, x, y);
    }

    // Velocity at an arbitrary position, interpolated from the MAC faces.
    void velocity_at(float x, float y, float& out_u, float& out_v) const noexcept {
        clamp_pos(x, y);
        out_u = bilerp(u_.data(), x + 0.5f, y);
        out_v = bilerp(v_.data(), x, y + 0.5f);
    }

    [[nodiscard]] bool solid_at(float x, float y) const noexcept {
        const int i = int(x + 0.5f), j = int(y + 0.5f);
        if (i < 1 || j < 1 || i > W_ || j > H_) return true;
        return solid_[idx(i, j)] != 0;
    }

    // Cell-centred views, refreshed at the end of every step.
    [[nodiscard]] const float* center_u() const noexcept { return uc_.data(); }
    [[nodiscard]] const float* center_v() const noexcept { return vc_.data(); }
    [[nodiscard]] const float* pressure() const noexcept { return p_.data(); }
    [[nodiscard]] const float* curl() const noexcept { return curl_.data(); }
    [[nodiscard]] const float* dye(int c) const noexcept { return dye_[c].data(); }
    [[nodiscard]] const std::uint8_t* solid() const noexcept { return solid_.data(); }

    FluidParams params;

private:
    void rebuild_masks();
    void compute_centered();
    void compute_curl();
    void vorticity_confinement(float dt);
    void project();
    void advect_velocity(float dt, float decay);
    void advect(float* dst, const float* src, const float* vu, const float* vv, float dt, float decay);
    void advect_maccormack(float* dst, const float* src, const float* vu, const float* vv, float dt,
                           float decay);

    void clamp_pos(float& x, float& y) const noexcept {
        x = std::clamp(x, 0.5f, float(W_) + 0.5f);
        y = std::clamp(y, 0.5f, float(H_) + 0.5f);
    }

    // Raw bilinear lookup in array coordinates (clamped to the array).
    [[nodiscard]] float bilerp(const float* f, float x, float y) const noexcept {
        x = std::clamp(x, 0.0f, float(W_) + 0.999f);
        y = std::clamp(y, 0.0f, float(H_) + 0.999f);
        const int i = int(x), j = int(y);
        const float sx = x - float(i), sy = y - float(j);
        const float* r0 = f + idx(i, j);
        const float* r1 = r0 + stride_;
        const float a = r0[0] + (r0[1] - r0[0]) * sx;
        const float b = r1[0] + (r1[1] - r1[0]) * sx;
        return a + (b - a) * sy;
    }

    int W_, H_, stride_;
    ThreadPool& pool_;

    std::vector<float> u_, v_, u_tmp_, v_tmp_;  // MAC face velocities
    std::vector<float> uc_, vc_;                // cell-centred velocity
    std::vector<float> p_, div_, curl_;
    std::vector<float> tmp_a_, tmp_b_, dye_tmp_;
    std::vector<float> fluid_;     // per cell: 1 fluid, 0 solid
    std::vector<float> open_u_;    // per u-face: 1 if both neighbours are fluid
    std::vector<float> open_v_;    // per v-face
    std::vector<float> inv_n_;     // per cell: 1 / number of open faces
    std::array<std::vector<float>, 3> dye_;
    std::vector<std::uint8_t> solid_;
    bool masks_dirty_ = true;
};

}  // namespace aurora
