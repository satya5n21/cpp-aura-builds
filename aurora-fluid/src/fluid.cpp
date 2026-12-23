#include "fluid.hpp"

#include <cmath>

namespace aurora {

Fluid::Fluid(int width, int height, ThreadPool& pool)
    : W_(width), H_(height), stride_(width + 2), pool_(pool) {
    const std::size_t n = std::size_t(W_ + 2) * std::size_t(H_ + 2);
    for (auto* f : {&u_, &v_, &u_tmp_, &v_tmp_, &uc_, &vc_, &p_, &div_, &curl_, &tmp_a_, &tmp_b_, &dye_tmp_,
                    &fluid_, &open_u_, &open_v_, &inv_n_})
        f->assign(n, 0.0f);
    for (auto& d : dye_) d.assign(n, 0.0f);
    solid_.assign(n, 0);
    clear();
}

void Fluid::clear() {
    for (auto* f : {&u_, &v_, &u_tmp_, &v_tmp_, &uc_, &vc_, &p_, &div_, &curl_, &tmp_a_, &tmp_b_, &dye_tmp_})
        std::fill(f->begin(), f->end(), 0.0f);
    for (auto& d : dye_) std::fill(d.begin(), d.end(), 0.0f);
    for (int j = 0; j < H_ + 2; ++j)
        for (int i = 0; i < W_ + 2; ++i)
            solid_[idx(i, j)] = (i == 0 || j == 0 || i == W_ + 1 || j == H_ + 1) ? 1 : 0;
    masks_dirty_ = true;
}

void Fluid::rebuild_masks() {
    const int n = int(solid_.size());
    const int s = stride_;
    for (int k = 0; k < n; ++k) {
        fluid_[k] = solid_[k] ? 0.0f : 1.0f;
        if (solid_[k]) {
            p_[k] = 0.0f;
            for (auto& d : dye_) d[k] = 0.0f;
        }
    }
    std::fill(open_u_.begin(), open_u_.end(), 0.0f);
    std::fill(open_v_.begin(), open_v_.end(), 0.0f);
    for (int j = 1; j <= H_ + 1; ++j) {
        for (int i = 1; i <= W_ + 1; ++i) {
            const int k = idx(i, j);
            open_u_[k] = fluid_[k - 1] * fluid_[k];
            open_v_[k] = fluid_[k - s] * fluid_[k];
            u_[k] *= open_u_[k];
            v_[k] *= open_v_[k];
        }
    }
    for (int j = 1; j <= H_; ++j) {
        for (int i = 1; i <= W_; ++i) {
            const int k = idx(i, j);
            const float c = open_u_[k] + open_u_[k + 1] + open_v_[k] + open_v_[k + s];
            inv_n_[k] = (fluid_[k] > 0.0f && c > 0.0f) ? 1.0f / c : 0.0f;
        }
    }
    masks_dirty_ = false;
}

void Fluid::step(float dt) {
    if (masks_dirty_) rebuild_masks();

    compute_centered();
    compute_curl();
    if (params.vorticity > 0.0f) vorticity_confinement(dt);

    project();
    compute_centered();  // divergence-free velocity at cell centres, for the dye

    const float vdecay = 1.0f / (1.0f + dt * params.velocity_dissipation);
    const float ddecay = 1.0f / (1.0f + dt * params.dye_dissipation);

    advect_velocity(dt, vdecay);  // writes u_tmp_ / v_tmp_
    for (auto& d : dye_) {
        if (params.maccormack) advect_maccormack(dye_tmp_.data(), d.data(), uc_.data(), vc_.data(), dt, ddecay);
        else advect(dye_tmp_.data(), d.data(), uc_.data(), vc_.data(), dt, ddecay);
        d.swap(dye_tmp_);
    }
    u_.swap(u_tmp_);
    v_.swap(v_tmp_);

    compute_centered();
}

void Fluid::compute_centered() {
    const int s = stride_;
    pool_.parallel_for(1, H_ + 1, [&](int j) {
        for (int i = 1, k = idx(1, j); i <= W_; ++i, ++k) {
            uc_[k] = 0.5f * (u_[k] + u_[k + 1]);
            vc_[k] = 0.5f * (v_[k] + v_[k + s]);
        }
    });
}

void Fluid::compute_curl() {
    const int s = stride_;
    const float* u = uc_.data();
    const float* v = vc_.data();
    float* c = curl_.data();
    pool_.parallel_for(1, H_ + 1, [&](int j) {
        for (int i = 1, k = idx(1, j); i <= W_; ++i, ++k)
            c[k] = 0.5f * ((v[k + 1] - v[k - 1]) - (u[k + s] - u[k - s])) * fluid_[k];
    });
}

void Fluid::vorticity_confinement(float dt) {
    const int s = stride_;
    const float* c = curl_.data();
    const float* f = fluid_.data();
    float* fx = tmp_a_.data();
    float* fy = tmp_b_.data();
    const float k_eps = dt * params.vorticity;

    // Force at cell centres: eps * (N x w), N = grad|w| / |grad|w||.
    pool_.parallel_for(1, H_ + 1, [&](int j) {
        for (int i = 1, k = idx(1, j); i <= W_; ++i, ++k) {
            const float gx = 0.5f * (std::fabs(c[k + 1]) - std::fabs(c[k - 1]));
            const float gy = 0.5f * (std::fabs(c[k + s]) - std::fabs(c[k - s]));
            const float inv = 1.0f / (std::sqrt(gx * gx + gy * gy) + 1e-5f);
            const float w = c[k] * k_eps * inv * f[k];
            fx[k] = gy * w;
            fy[k] = -gx * w;
        }
    });
    // Average onto the faces.
    pool_.parallel_for(1, H_ + 2, [&](int j) {
        for (int i = 1, k = idx(1, j); i <= W_ + 1; ++i, ++k) {
            u_[k] += 0.5f * (fx[k - 1] + fx[k]) * open_u_[k];
            v_[k] += 0.5f * (fy[k - s] + fy[k]) * open_v_[k];
        }
    });
}

void Fluid::project() {
    const int s = stride_;
    float* u = u_.data();
    float* v = v_.data();
    float* p = p_.data();
    float* dv = div_.data();
    const float* f = fluid_.data();
    const float* ou = open_u_.data();
    const float* ov = open_v_.data();
    const float* inv = inv_n_.data();

    // Net outflow of each cell (closed faces already carry zero velocity).
    pool_.parallel_for(1, H_ + 1, [&](int j) {
        for (int i = 1, k = idx(1, j); i <= W_; ++i, ++k)
            dv[k] = f[k] * ((u[k + 1] - u[k]) + (v[k + s] - v[k]));
    });

    // Red-black SOR on lap(p) = div over open faces, warm-started from last frame.
    const float w = params.sor_omega;
    for (int it = 0; it < params.pressure_iterations; ++it) {
        for (int color = 0; color < 2; ++color) {
            pool_.parallel_for(1, H_ + 1, [&](int j) {
                const int i0 = 1 + ((1 + j + color) & 1);  // (i + j) % 2 == color
                for (int i = i0; i <= W_; i += 2) {
                    const int k = idx(i, j);
                    const float sum =
                        p[k - 1] * ou[k] + p[k + 1] * ou[k + 1] + p[k - s] * ov[k] + p[k + s] * ov[k + s];
                    p[k] += f[k] * w * ((sum - dv[k]) * inv[k] - p[k]);
                }
            });
        }
    }

    // Subtract the pressure gradient on every open face.
    pool_.parallel_for(1, H_ + 2, [&](int j) {
        for (int i = 1, k = idx(1, j); i <= W_ + 1; ++i, ++k) {
            u[k] -= (p[k] - p[k - 1]) * ou[k];
            v[k] -= (p[k] - p[k - s]) * ov[k];
        }
    });
}

void Fluid::advect_velocity(float dt, float decay) {
    // RK2 (midpoint) backtrace from each open face.
    auto backtrace = [&](float x, float y, float u0, float v0, float& bx, float& by) {
        float um, vm;
        velocity_at(x - 0.5f * dt * u0, y - 0.5f * dt * v0, um, vm);
        bx = x - dt * um;
        by = y - dt * vm;
    };
    pool_.parallel_for(1, H_ + 2, [&](int j) {
        for (int i = 1, k = idx(1, j); i <= W_ + 1; ++i, ++k) {
            if (open_u_[k] > 0.0f) {
                const float x = float(i) - 0.5f, y = float(j);
                float pu, pv, bx, by;
                velocity_at(x, y, pu, pv);
                backtrace(x, y, pu, pv, bx, by);
                float su, sv;
                velocity_at(bx, by, su, sv);
                u_tmp_[k] = su * decay;
            } else {
                u_tmp_[k] = 0.0f;
            }
            if (open_v_[k] > 0.0f) {
                const float x = float(i), y = float(j) - 0.5f;
                float pu, pv, bx, by;
                velocity_at(x, y, pu, pv);
                backtrace(x, y, pu, pv, bx, by);
                float su, sv;
                velocity_at(bx, by, su, sv);
                v_tmp_[k] = sv * decay;
            } else {
                v_tmp_[k] = 0.0f;
            }
        }
    });
}

void Fluid::advect(float* dst, const float* src, const float* vu, const float* vv, float dt, float decay) {
    const float* f = fluid_.data();
    pool_.parallel_for(1, H_ + 1, [&](int j) {
        for (int i = 1, k = idx(1, j); i <= W_; ++i, ++k) {
            const float x = float(i) - dt * vu[k];
            const float y = float(j) - dt * vv[k];
            dst[k] = sample(src, x, y) * decay * f[k];
        }
    });
}

void Fluid::advect_maccormack(float* dst, const float* src, const float* vu, const float* vv, float dt,
                              float decay) {
    float* fwd = tmp_a_.data();
    float* bwd = tmp_b_.data();
    advect(fwd, src, vu, vv, dt, 1.0f);
    advect(bwd, fwd, vu, vv, -dt, 1.0f);

    const float* f = fluid_.data();
    pool_.parallel_for(1, H_ + 1, [&](int j) {
        for (int i = 1, k = idx(1, j); i <= W_; ++i, ++k) {
            // Error-corrected value, limited to the range of the cells the
            // forward step interpolated from (keeps it stable and monotone).
            float x = float(i) - dt * vu[k];
            float y = float(j) - dt * vv[k];
            clamp_pos(x, y);
            const float* r0 = src + idx(int(x), int(y));
            const float* r1 = r0 + stride_;
            const float lo = std::min(std::min(r0[0], r0[1]), std::min(r1[0], r1[1]));
            const float hi = std::max(std::max(r0[0], r0[1]), std::max(r1[0], r1[1]));
            const float val = fwd[k] + 0.5f * (src[k] - bwd[k]);
            dst[k] = std::clamp(val, lo, hi) * decay * f[k];
        }
    });
}

namespace {
struct Box {
    int i0, i1, j0, j1;
};
Box brush_box(float x, float y, float reach, int max_i, int max_j) {
    return {std::max(1, int(std::floor(x - reach))), std::min(max_i, int(std::ceil(x + reach))),
            std::max(1, int(std::floor(y - reach))), std::min(max_j, int(std::ceil(y + reach)))};
}
}  // namespace

void Fluid::splat(float x, float y, float target_u, float target_v, float r, float g, float b, float radius,
                  float strength) {
    if (masks_dirty_) rebuild_masks();
    const Box bx = brush_box(x, y, radius * 3.0f, W_ + 1, H_ + 1);
    const float inv_r2 = 1.0f / (radius * radius);
    auto gauss = [&](float px, float py) {
        const float dx = px - x, dy = py - y;
        return std::exp(-(dx * dx + dy * dy) * inv_r2);
    };
    for (int j = bx.j0; j <= bx.j1; ++j) {
        for (int i = bx.i0; i <= bx.i1; ++i) {
            const int k = idx(i, j);
            if (strength > 0.0f) {
                const float au = strength * gauss(float(i) - 0.5f, float(j)) * open_u_[k];
                const float av = strength * gauss(float(i), float(j) - 0.5f) * open_v_[k];
                u_[k] += (target_u - u_[k]) * au;
                v_[k] += (target_v - v_[k]) * av;
            }
            if (i <= W_ && j <= H_ && !solid_[k]) {
                const float w = gauss(float(i), float(j));
                dye_[0][k] += r * w;
                dye_[1][k] += g * w;
                dye_[2][k] += b * w;
            }
        }
    }
}

void Fluid::swirl(float x, float y, float speed, float radius) {
    if (masks_dirty_) rebuild_masks();
    const Box bx = brush_box(x, y, radius * 3.0f, W_ + 1, H_ + 1);
    const float inv_r2 = 1.0f / (radius * radius);
    const float k_speed = speed / radius;
    for (int j = bx.j0; j <= bx.j1; ++j) {
        for (int i = bx.i0; i <= bx.i1; ++i) {
            const int k = idx(i, j);
            {  // u-face at (i - 0.5, j): tangential x-component is -dy
                const float dx = float(i) - 0.5f - x, dy = float(j) - y;
                const float w = std::exp(-(dx * dx + dy * dy) * inv_r2) * 0.35f * open_u_[k];
                u_[k] += (-dy * k_speed - u_[k]) * w;
            }
            {  // v-face at (i, j - 0.5): tangential y-component is +dx
                const float dx = float(i) - x, dy = float(j) - 0.5f - y;
                const float w = std::exp(-(dx * dx + dy * dy) * inv_r2) * 0.35f * open_v_[k];
                v_[k] += (dx * k_speed - v_[k]) * w;
            }
        }
    }
}

void Fluid::clear_solids() {
    for (int j = 1; j <= H_; ++j)
        for (int i = 1; i <= W_; ++i) solid_[idx(i, j)] = 0;
    masks_dirty_ = true;
}

void Fluid::paint_solid(float x, float y, float radius, bool make_solid) {
    const Box bx = brush_box(x, y, radius, W_, H_);
    const float r2 = radius * radius;
    for (int j = bx.j0; j <= bx.j1; ++j) {
        for (int i = bx.i0; i <= bx.i1; ++i) {
            const float dx = float(i) - x, dy = float(j) - y;
            if (dx * dx + dy * dy > r2) continue;
            solid_[idx(i, j)] = make_solid ? 1 : 0;
            masks_dirty_ = true;
        }
    }
}

}  // namespace aurora
