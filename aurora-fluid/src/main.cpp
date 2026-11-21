// Aurora - a real-time, interactive 2D fluid simulation in C++20.
//
//   aurora [grid_width] [particle_count]
//
// The whole simulation runs on the CPU across all cores; raylib is only
// used to open a window, read input and blit the finished images.

#include <raylib.h>
#include <rlgl.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "color.hpp"
#include "fluid.hpp"
#include "particles.hpp"
#include "thread_pool.hpp"

using namespace aurora;

namespace {

constexpr int kScreenW = 1280;
constexpr int kScreenH = 720;
constexpr int kBloomDown = 4;

enum class View : int { Dye, Velocity, Pressure, Curl, Count };

const char* view_name(View v) {
    switch (v) {
        case View::Dye: return "dye";
        case View::Velocity: return "velocity";
        case View::Pressure: return "pressure";
        case View::Curl: return "vorticity";
        default: return "?";
    }
}

Texture2D make_texture(int w, int h) {
    Image img = GenImageColor(w, h, BLACK);
    Texture2D t = LoadTextureFromImage(img);
    UnloadImage(img);
    SetTextureFilter(t, TEXTURE_FILTER_BILINEAR);
    return t;
}

class App {
public:
    App(int grid_w, int particle_count)
        : fluid_(grid_w, grid_w * kScreenH / kScreenW, pool_),
          W_(fluid_.width()),
          H_(fluid_.height()),
          bw_(W_ / kBloomDown),
          bh_(H_ / kBloomDown),
          cell_px_(float(kScreenW) / float(W_)),
          particle_count_(particle_count) {
        particles_.resize(particle_count_, fluid_);
        dye_px_.assign(std::size_t(W_) * H_, Rgba8{0, 0, 0, 255});
        bloom_px_.assign(std::size_t(bw_) * bh_, Rgba8{0, 0, 0, 255});
        bloom_a_.assign(std::size_t(bw_) * bh_, Color3{});
        bloom_b_.assign(std::size_t(bw_) * bh_, Color3{});
        part_px_.assign(std::size_t(kScreenW) * kScreenH, Rgba8{0, 0, 0, 255});
        dye_tex_ = make_texture(W_, H_);
        bloom_tex_ = make_texture(bw_, bh_);
        part_tex_ = make_texture(kScreenW, kScreenH);
        brush_ = 4.0f * float(W_) / 400.0f;
    }

    ~App() {
        UnloadTexture(dye_tex_);
        UnloadTexture(bloom_tex_);
        UnloadTexture(part_tex_);
    }

    App(const App&) = delete;
    App& operator=(const App&) = delete;

    void run(float shot_after = 0.0f) {
        shot_after_ = shot_after;
        while (!WindowShouldClose() && !quit_) {
            float dt = std::min(GetFrameTime(), 1.0f / 30.0f);
            if (dt <= 0.0f) dt = 1.0f / 60.0f;

            handle_keys();
            handle_mouse(dt);

            const bool stepping = !paused_ || step_once_;
            if (stepping) {
                const float sdt = paused_ ? 1.0f / 60.0f : dt;
                sim_time_ += sdt;
                if (ambient_ && idle_ > 3.0f) run_ambient(sdt);

                const auto t0 = Clock::now();
                fluid_.step(sdt);
                if (show_particles_) particles_.update(fluid_, sdt, pool_);
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                sim_ms_ = sim_ms_ * 0.92 + ms * 0.08;
                step_once_ = false;
            }
            idle_ += dt;

            build_dye_image();
            UpdateTexture(dye_tex_, dye_px_.data());
            if (bloom_) {
                build_bloom();
                UpdateTexture(bloom_tex_, bloom_px_.data());
            }
            if (show_particles_ && stepping) {
                build_particle_layer(dt);
                UpdateTexture(part_tex_, part_px_.data());
            }

            draw();
        }
    }

private:
    using Clock = std::chrono::steady_clock;

    const Palette& palette() const { return palettes()[std::size_t(palette_)]; }

    // ---- Input --------------------------------------------------------------
    void handle_keys() {
        if (IsKeyPressed(KEY_SPACE)) paused_ = !paused_;
        if (IsKeyPressed(KEY_N)) step_once_ = true;
        if (IsKeyPressed(KEY_R)) reset();
        if (IsKeyPressed(KEY_V)) view_ = View((int(view_) + 1) % int(View::Count));
        if (IsKeyPressed(KEY_C)) palette_ = (palette_ + 1) % int(palettes().size());
        if (IsKeyPressed(KEY_P)) {
            show_particles_ = !show_particles_;
            std::fill(part_px_.begin(), part_px_.end(), Rgba8{0, 0, 0, 255});
        }
        if (IsKeyPressed(KEY_B)) bloom_ = !bloom_;
        if (IsKeyPressed(KEY_M)) fluid_.params.maccormack = !fluid_.params.maccormack;
        if (IsKeyPressed(KEY_A)) ambient_ = !ambient_;
        if (IsKeyPressed(KEY_H)) show_help_ = !show_help_;
        if (IsKeyPressed(KEY_LEFT_BRACKET))
            fluid_.params.vorticity = std::max(0.0f, fluid_.params.vorticity - 4.0f);
        if (IsKeyPressed(KEY_RIGHT_BRACKET))
            fluid_.params.vorticity = std::min(120.0f, fluid_.params.vorticity + 4.0f);
    }

    void handle_mouse(float dt) {
        const Vector2 m = GetMousePosition();
        const Vector2 g{m.x / cell_px_ + 0.5f, m.y / cell_px_ + 0.5f};

        const float wheel = GetMouseWheelMove();
        if (wheel != 0.0f) brush_ = std::clamp(brush_ * std::pow(1.15f, wheel), 1.5f, 40.0f);

        const bool ctrl = IsKeyDown(KEY_LEFT_CONTROL) || IsKeyDown(KEY_RIGHT_CONTROL);
        const bool shift = IsKeyDown(KEY_LEFT_SHIFT) || IsKeyDown(KEY_RIGHT_SHIFT);
        const bool left = IsMouseButtonDown(MOUSE_BUTTON_LEFT);
        const bool right = IsMouseButtonDown(MOUSE_BUTTON_RIGHT);
        if (IsMouseButtonPressed(MOUSE_BUTTON_LEFT) || IsMouseButtonPressed(MOUSE_BUTTON_RIGHT)) prev_ = g;

        if (left || right) {
            idle_ = 0.0f;
            const float dx = g.x - prev_.x, dy = g.y - prev_.y;
            const float dist = std::sqrt(dx * dx + dy * dy);
            const int steps = std::max(1, int(std::ceil(dist / (brush_ * 0.35f))));

            float vx = dx / dt * 1.3f, vy = dy / dt * 1.3f;
            const float vlen = std::sqrt(vx * vx + vy * vy);
            constexpr float kMaxSpeed = 1400.0f;
            if (vlen > kMaxSpeed) { vx *= kMaxSpeed / vlen; vy *= kMaxSpeed / vlen; }
            const float strength = std::clamp(vlen / 120.0f, 0.0f, 0.9f);

            const Color3 c = palette().cyclic(float(GetTime()) * 0.08f) * (0.9f * dt * 60.0f / float(steps));
            for (int s = 1; s <= steps; ++s) {
                const float t = float(s) / float(steps);
                const float x = prev_.x + dx * t, y = prev_.y + dy * t;
                if (ctrl) {
                    fluid_.paint_solid(x, y, brush_, left);
                } else if (left) {
                    fluid_.splat(x, y, vx, vy, c.r, c.g, c.b, brush_, strength);
                } else {
                    const float speed = (shift ? -500.0f : 500.0f) * float(W_) / 400.0f;
                    fluid_.swirl(x, y, speed, brush_ * 1.6f);
                    const Color3 cs = c * 0.25f;
                    fluid_.splat(x, y, 0.0f, 0.0f, cs.r, cs.g, cs.b, brush_, 0.0f);
                }
            }
        }
        prev_ = g;
    }

    void run_ambient(float dt) {
        // Three jets orbit the centre and aim (wobbling) at it, so their
        // streams collide and roll up into vortices.
        const float scale = float(W_) / 400.0f;
        const float cx = float(W_) * 0.5f, cy = float(H_) * 0.5f, r = float(H_) * 0.36f;
        for (int k = 0; k < 3; ++k) {
            const float a = sim_time_ * 0.3f + float(k) * 2.0944f;
            const float px = cx + r * std::cos(a) * 1.45f;
            const float py = cy + r * std::sin(a);
            const float aim = std::atan2(cy - py, cx - px) + 0.7f * std::sin(sim_time_ * 0.8f + float(k) * 1.7f);
            const float speed = 260.0f * scale;
            const Color3 c = palette().cyclic(sim_time_ * 0.05f + float(k) / 3.0f) * (0.55f * dt * 60.0f);
            fluid_.splat(px, py, std::cos(aim) * speed, std::sin(aim) * speed, c.r, c.g, c.b, 3.2f * scale, 0.8f);
        }
    }

    void reset() {
        fluid_.clear();
        particles_.resize(particle_count_, fluid_);
        std::fill(part_px_.begin(), part_px_.end(), Rgba8{0, 0, 0, 255});
    }

    // ---- Image building -----------------------------------------------------
    float max_abs_interior(const float* f) const {
        float m = 1e-6f;
        for (int j = 1; j <= H_; ++j)
            for (int i = 1; i <= W_; ++i) m = std::max(m, std::fabs(f[fluid_.idx(i, j)]));
        return m;
    }

    void build_dye_image() {
        const float* d0 = fluid_.dye(0);
        const float* d1 = fluid_.dye(1);
        const float* d2 = fluid_.dye(2);
        const float* u = fluid_.center_u();
        const float* v = fluid_.center_v();
        const std::uint8_t* solid = fluid_.solid();
        const View view = view_;

        const float* signed_field = view == View::Pressure ? fluid_.pressure() : fluid_.curl();
        const float inv_scale =
            (view == View::Pressure || view == View::Curl) ? 1.0f / (0.6f * max_abs_interior(signed_field)) : 1.0f;
        const float vel_scale = 1.0f / (90.0f * float(W_) / 400.0f);
        const Color3 warm{1.0f, 0.45f, 0.12f}, cool{0.12f, 0.5f, 1.0f};

        pool_.parallel_for(0, H_, [&](int y) {
            Rgba8* out = dye_px_.data() + std::size_t(y) * W_;
            for (int x = 0; x < W_; ++x) {
                const int k = fluid_.idx(x + 1, y + 1);
                if (solid[k]) {
                    out[x] = Rgba8{34, 38, 48, 255};
                    continue;
                }
                Color3 c;
                switch (view) {
                    case View::Dye:
                        c = {1.0f - std::exp(-d0[k]), 1.0f - std::exp(-d1[k]), 1.0f - std::exp(-d2[k])};
                        break;
                    case View::Velocity: {
                        const float mag = std::sqrt(u[k] * u[k] + v[k] * v[k]);
                        const float hue = std::atan2(v[k], u[k]) * 0.15915494f + 0.5f;
                        c = hsv(hue, 0.8f, 1.0f - std::exp(-mag * vel_scale));
                        break;
                    }
                    default: {
                        const float t = std::tanh(signed_field[k] * inv_scale);
                        c = t >= 0.0f ? warm * t : cool * -t;
                        break;
                    }
                }
                out[x] = Rgba8{to_u8(c.r), to_u8(c.g), to_u8(c.b), 255};
            }
        });
    }

    void build_bloom() {
        // 4x4 box downsample with a soft "brightness squared" threshold,
        // then two passes of a separable 5-tap binomial blur.
        constexpr float kInv = 1.0f / (255.0f * kBloomDown * kBloomDown);
        pool_.parallel_for(0, bh_, [&](int by) {
            for (int bx = 0; bx < bw_; ++bx) {
                Color3 acc;
                for (int yy = 0; yy < kBloomDown; ++yy) {
                    const Rgba8* row = dye_px_.data() + std::size_t(by * kBloomDown + yy) * W_ + bx * kBloomDown;
                    for (int xx = 0; xx < kBloomDown; ++xx)
                        acc += Color3{float(row[xx].r), float(row[xx].g), float(row[xx].b)};
                }
                acc = acc * kInv;
                bloom_a_[std::size_t(by) * bw_ + bx] = Color3{acc.r * acc.r, acc.g * acc.g, acc.b * acc.b};
            }
        });

        auto blur = [&](const std::vector<Color3>& src, std::vector<Color3>& dst, bool horizontal) {
            pool_.parallel_for(0, bh_, [&](int y) {
                for (int x = 0; x < bw_; ++x) {
                    Color3 acc;
                    constexpr float w[5] = {1.0f / 16, 4.0f / 16, 6.0f / 16, 4.0f / 16, 1.0f / 16};
                    for (int t = -2; t <= 2; ++t) {
                        const int sx = horizontal ? std::clamp(x + t, 0, bw_ - 1) : x;
                        const int sy = horizontal ? y : std::clamp(y + t, 0, bh_ - 1);
                        acc += src[std::size_t(sy) * bw_ + sx] * w[t + 2];
                    }
                    dst[std::size_t(y) * bw_ + x] = acc;
                }
            });
        };
        for (int pass = 0; pass < 2; ++pass) {
            blur(bloom_a_, bloom_b_, true);
            blur(bloom_b_, bloom_a_, false);
        }

        pool_.parallel_for(0, bh_, [&](int y) {
            for (int x = 0; x < bw_; ++x) {
                const Color3 c = bloom_a_[std::size_t(y) * bw_ + x] * 1.8f;
                bloom_px_[std::size_t(y) * bw_ + x] = Rgba8{to_u8(c.r), to_u8(c.g), to_u8(c.b), 255};
            }
        });
    }

    void build_particle_layer(float dt) {
        // Fade the previous frame instead of clearing it -> motion trails.
        const int fade = int(256.0f * std::pow(0.80f, dt * 60.0f));
        pool_.parallel_for(0, kScreenH, [&](int y) {
            Rgba8* row = part_px_.data() + std::size_t(y) * kScreenW;
            for (int x = 0; x < kScreenW; ++x) {
                row[x].r = std::uint8_t((row[x].r * fade) >> 8);
                row[x].g = std::uint8_t((row[x].g * fade) >> 8);
                row[x].b = std::uint8_t((row[x].b * fade) >> 8);
            }
        });
        particles_.draw(part_px_.data(), kScreenW, kScreenH, cell_px_, palette(), 0.55f);
    }

    // ---- Drawing ------------------------------------------------------------
    void draw() {
        const float gw = float(W_) * cell_px_, gh = float(H_) * cell_px_;
        BeginDrawing();
        ClearBackground(BLACK);
        DrawTexturePro(dye_tex_, {0, 0, float(W_), float(H_)}, {0, 0, gw, gh}, {0, 0}, 0.0f, WHITE);

        BeginBlendMode(BLEND_ADDITIVE);
        if (bloom_) {
            const float s = float(kBloomDown) * cell_px_;
            DrawTexturePro(bloom_tex_, {0, 0, float(bw_), float(bh_)}, {0, 0, float(bw_) * s, float(bh_) * s},
                           {0, 0}, 0.0f, Color{255, 255, 255, 210});
        }
        if (show_particles_) DrawTexture(part_tex_, 0, 0, WHITE);
        EndBlendMode();

        const Vector2 m = GetMousePosition();
        DrawCircleLinesV(m, brush_ * cell_px_, Color{255, 255, 255, 70});

        draw_hud();
        if (shot_after_ > 0.0f && GetTime() >= double(shot_after_)) {
            rlDrawRenderBatchActive();  // flush batched draws (HUD) before reading pixels
            TakeScreenshot("aurora_shot.png");
            quit_ = true;
        }
        EndDrawing();
    }

    void draw_hud() const {
        const Color dim{200, 210, 225, 255};
        DrawRectangle(12, 12, 470, 82, Color{0, 0, 0, 150});
        DrawText("AURORA", 24, 20, 24, Color{120, 255, 210, 255});
        DrawText(paused_ ? "PAUSED" : "real-time fluid  |  C++20", 140, 26, 14, dim);
        DrawText(TextFormat("%3d FPS   sim %5.2f ms   grid %dx%d   %u threads", GetFPS(), sim_ms_, W_, H_,
                            pool_.thread_count()),
                 24, 52, 16, RAYWHITE);
        DrawText(TextFormat("%dk particles   view: %s   palette: %s   vort %.0f   %s",
                            show_particles_ ? particles_.count() / 1000 : 0, view_name(view_), palette().name,
                            fluid_.params.vorticity, fluid_.params.maccormack ? "dye: MacCormack" : "dye: semi-Lagrangian"),
                 24, 72, 14, dim);

        if (!show_help_) return;
        const int y0 = kScreenH - 74;
        DrawRectangle(12, y0, 760, 62, Color{0, 0, 0, 150});
        DrawText("LMB paint   RMB vortex (Shift: reverse)   Ctrl+LMB wall   Ctrl+RMB erase wall   Wheel brush size",
                 24, y0 + 10, 14, dim);
        DrawText("Space pause   N step   R reset   V view   C palette   P particles   B bloom   M advection", 24,
                 y0 + 28, 14, dim);
        DrawText("A ambient jets   [ ] vorticity   H hide help   F12 screenshot   Esc quit", 24, y0 + 46, 14, dim);
    }

    // ---- State --------------------------------------------------------------
    ThreadPool pool_;  // first: everything else uses it
    Fluid fluid_;
    Particles particles_;

    int W_, H_, bw_, bh_;
    float cell_px_;
    int particle_count_;

    std::vector<Rgba8> dye_px_, bloom_px_, part_px_;
    std::vector<Color3> bloom_a_, bloom_b_;
    Texture2D dye_tex_{}, bloom_tex_{}, part_tex_{};

    View view_ = View::Dye;
    int palette_ = 0;
    bool paused_ = false, step_once_ = false;
    bool show_particles_ = true, bloom_ = true, ambient_ = true, show_help_ = true;
    float brush_ = 4.0f;
    float sim_time_ = 0.0f;
    float idle_ = 100.0f;  // seconds since the last mouse interaction
    double sim_ms_ = 0.0;
    Vector2 prev_{0, 0};
    float shot_after_ = 0.0f;
    bool quit_ = false;
};

}  // namespace

int main(int argc, char** argv) {
    int grid_w = 400;
    int particle_count = 120000;
    float shot_after = 0.0f;  // --shot <seconds>: save aurora_shot.png and exit
    int positional = 0;
    for (int a = 1; a < argc; ++a) {
        if (std::strcmp(argv[a], "--shot") == 0 && a + 1 < argc) {
            shot_after = float(std::atof(argv[++a]));
        } else if (positional == 0) {
            grid_w = std::clamp(std::atoi(argv[a]), 64, 1280);
            ++positional;
        } else if (positional == 1) {
            particle_count = std::clamp(std::atoi(argv[a]), 0, 2000000);
            ++positional;
        }
    }

    SetTraceLogLevel(LOG_WARNING);
    SetConfigFlags(FLAG_VSYNC_HINT);
    InitWindow(kScreenW, kScreenH, "Aurora - real-time fluid in C++20");
    {
        App app(grid_w, particle_count);
        app.run(shot_after);
    }
    CloseWindow();
    return 0;
}
