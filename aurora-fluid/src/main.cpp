// Aurora - a real-time, interactive 2D fluid simulation in C++20.
//
//   aurora [grid_width] [particle_count]          interactive window
//   aurora --shot <seconds>                       save aurora_shot.png and exit
//   aurora --record out.mp4 [--vertical] [--seconds 42] [--ffmpeg path]
//                                                 scripted, frame-perfect video
//
// The whole simulation runs on the CPU across all cores; raylib is only
// used to open a window, read input and blit the finished images.

#include <raylib.h>
#include <rlgl.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "color.hpp"
#include "fluid.hpp"
#include "particles.hpp"
#include "thread_pool.hpp"

using namespace aurora;

namespace {

constexpr int kBloomDown = 4;
constexpr float kTau = 6.2831853f;

enum class View : int { Dye, Velocity, Pressure, Curl, Count };
enum class Tool { Paint, Swirl, SwirlReverse, Wall, Erase };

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

struct Options {
    int grid_w = -1;  // -1: pick a default for the mode
    int particles = -1;
    float shot_after = 0.0f;
    std::string record_path;
    bool vertical = false;
    float seconds = 42.0f;
    std::string ffmpeg = "ffmpeg";
    int encoder_threads = 2;  // keep x264 off the cores the solver uses
};

// ---- Scripted demo ("director") ---------------------------------------------
// Everything is in normalised [0,1] screen coordinates so the same script
// works for landscape and vertical output.

struct Segment {
    float t0, t1;
    Tool tool;
    float brush;  // multiplier of the default brush
    std::function<Vector2(float)> path;  // u in [0,1] -> normalised position
};

struct Event {
    float t;
    std::function<void()> fire;
    bool done = false;
};

struct Caption {
    float t0, t1;
    const char* text;
};

Vector2 lerp2(Vector2 a, Vector2 b, float t) { return {a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t}; }
float smooth(float u) { return u * u * (3.0f - 2.0f * u); }

class App {
public:
    App(int grid_w, int particle_count, int out_w, int out_h)
        : fluid_(grid_w, std::max(16, int(std::lround(float(grid_w) * float(out_h) / float(out_w)))), pool_),
          W_(fluid_.width()),
          H_(fluid_.height()),
          bw_(W_ / kBloomDown),
          bh_(H_ / kBloomDown),
          out_w_(out_w),
          out_h_(out_h),
          cell_px_(float(out_w) / float(W_)),
          scale_(float(std::min(W_, H_)) / 225.0f),
          particle_count_(particle_count) {
        particles_.resize(particle_count_, fluid_);
        dye_px_.assign(std::size_t(W_) * H_, Rgba8{0, 0, 0, 255});
        bloom_px_.assign(std::size_t(bw_) * bh_, Rgba8{0, 0, 0, 255});
        bloom_a_.assign(std::size_t(bw_) * bh_, Color3{});
        bloom_b_.assign(std::size_t(bw_) * bh_, Color3{});
        part_px_.assign(std::size_t(out_w_) * out_h_, Rgba8{0, 0, 0, 255});
        dye_tex_ = make_texture(W_, H_);
        bloom_tex_ = make_texture(bw_, bh_);
        part_tex_ = make_texture(out_w_, out_h_);
        brush_ = 4.0f * scale_;
    }

    ~App() {
        UnloadTexture(dye_tex_);
        UnloadTexture(bloom_tex_);
        UnloadTexture(part_tex_);
        if (has_font_) UnloadFont(font_);
    }

    App(const App&) = delete;
    App& operator=(const App&) = delete;

    // ---- Interactive mode ---------------------------------------------------
    void run(float shot_after) {
        while (!WindowShouldClose()) {
            float dt = std::min(GetFrameTime(), 1.0f / 30.0f);
            if (dt <= 0.0f) dt = 1.0f / 60.0f;

            handle_keys();
            handle_mouse(dt);
            const bool stepping = !paused_ || step_once_;
            if (stepping) {
                simulate(paused_ ? 1.0f / 60.0f : dt);
                step_once_ = false;
            }
            idle_ += dt;
            upload_layers(dt, stepping);

            BeginDrawing();
            draw_scene();
            DrawCircleLinesV(GetMousePosition(), brush_ * cell_px_, Color{255, 255, 255, 70});
            draw_hud();
            const bool shoot = shot_after > 0.0f && GetTime() >= double(shot_after);
            if (shoot) {
                rlDrawRenderBatchActive();  // flush batched draws (HUD) before reading pixels
                TakeScreenshot("aurora_shot.png");
            }
            EndDrawing();
            if (shoot) break;
        }
    }

    // ---- Record mode --------------------------------------------------------
    // Fixed 60 Hz timestep, rendered offscreen at full output resolution and
    // piped as raw RGBA into ffmpeg. Never drops a frame, however slow the PC.
    bool record(const Options& opt) {
        load_font();
        ambient_ = true;
        idle_ = 100.0f;

        // Benchmark the exact recording configuration with no encoder
        // competing for cores, so the number shown in the video is the
        // real per-frame simulation cost on this machine.
        {
            std::vector<double> samples;
            for (int i = 0; i < 180 && !WindowShouldClose(); ++i) {
                if (ambient_) run_ambient(1.0f / 60.0f);
                sim_time_ += 1.0f / 60.0f;
                const auto t0 = Clock::now();
                fluid_.step(1.0f / 60.0f);
                particles_.update(fluid_, 1.0f / 60.0f, pool_);
                if (i >= 30)
                    samples.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
                if (i % 10 == 0) {
                    BeginDrawing();
                    ClearBackground(BLACK);
                    DrawText(TextFormat("benchmarking solver... %d%%", i * 100 / 180), 16, 16, 20, RAYWHITE);
                    EndDrawing();
                }
            }
            if (!samples.empty()) {
                std::nth_element(samples.begin(), samples.begin() + samples.size() / 2, samples.end());
                bench_ms_ = samples[samples.size() / 2];
            }
            reset();
            sim_time_ = 0.0f;
        }
        build_script();

        std::string cmd = "\"" + opt.ffmpeg + "\" -loglevel error -y -f rawvideo -pix_fmt rgba -s " +
                          std::to_string(out_w_) + "x" + std::to_string(out_h_) +
                          " -r 60 -i - -vf vflip -c:v libx264 -preset medium -crf 18 -maxrate 25M -bufsize 50M -threads " +
                          std::to_string(opt.encoder_threads) + " -pix_fmt yuv420p"
                          " -movflags +faststart \"" + opt.record_path + "\"";
#ifdef _WIN32
        cmd = "\"" + cmd + "\"";  // cmd.exe /c strips one pair of outer quotes
        FILE* pipe = _popen(cmd.c_str(), "wb");
#else
        FILE* pipe = popen(cmd.c_str(), "w");
#endif
        if (!pipe) {
            TraceLog(LOG_ERROR, "could not start ffmpeg: %s", cmd.c_str());
            return false;
        }

        RenderTexture2D target = LoadRenderTexture(out_w_, out_h_);
        constexpr float dt = 1.0f / 60.0f;
        const int total = int(opt.seconds * 60.0f);
        bool ok = true;
        const auto t_start = Clock::now();

        for (int frame = 0; frame < total && !WindowShouldClose(); ++frame) {
            clock_ = float(frame) * dt;
            direct(clock_, dt);
            simulate(dt);
            upload_layers(dt, true);

            BeginTextureMode(target);
            draw_scene();
            draw_record_overlay();
            EndTextureMode();

            Image img = LoadImageFromTexture(target.texture);
            const std::size_t bytes = std::size_t(out_w_) * std::size_t(out_h_) * 4;
            ok = std::fwrite(img.data, 1, bytes, pipe) == bytes;
            UnloadImage(img);
            if (!ok) break;

            // Scaled preview so you can watch the render happen.
            BeginDrawing();
            ClearBackground(BLACK);
            const float pw = float(GetScreenWidth()), ph = float(GetScreenHeight());
            DrawTexturePro(target.texture, {0, 0, float(out_w_), -float(out_h_)}, {0, 0, pw, ph}, {0, 0}, 0.0f,
                           WHITE);
            const double elapsed = std::chrono::duration<double>(Clock::now() - t_start).count();
            DrawRectangle(0, int(ph) - 26, int(pw), 26, Color{0, 0, 0, 180});
            DrawText(TextFormat("REC %d/%d  (%.0f%%)  %.1f fps render", frame + 1, total,
                                100.0 * (frame + 1) / total, (frame + 1) / std::max(elapsed, 1e-3)),
                     8, int(ph) - 20, 16, Color{255, 90, 90, 255});
            EndDrawing();
        }

        UnloadRenderTexture(target);
#ifdef _WIN32
        const int rc = _pclose(pipe);
#else
        const int rc = pclose(pipe);
#endif
        return ok && rc == 0;
    }

private:
    using Clock = std::chrono::steady_clock;

    const Palette& palette() const { return palettes()[std::size_t(palette_)]; }

    // ---- Simulation ---------------------------------------------------------
    void simulate(float dt) {
        sim_time_ += dt;
        if (ambient_ && idle_ > 3.0f) run_ambient(dt);
        const auto t0 = Clock::now();
        fluid_.step(dt);
        if (show_particles_) particles_.update(fluid_, dt, pool_);
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        sim_ms_ = sim_ms_ * 0.92 + ms * 0.08;
    }

    void upload_layers(float dt, bool stepping) {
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
    }

    void set_particles(bool on) {
        show_particles_ = on;
        std::fill(part_px_.begin(), part_px_.end(), Rgba8{0, 0, 0, 255});
    }

    // One brush stroke from `from` to `to` (grid units) over one frame.
    void apply_stroke(Vector2 from, Vector2 to, float dt, Tool tool, float brush) {
        const float dx = to.x - from.x, dy = to.y - from.y;
        const float dist = std::sqrt(dx * dx + dy * dy);
        const int steps = std::max(1, int(std::ceil(dist / (brush * 0.35f))));

        float vx = dx / dt * 1.3f, vy = dy / dt * 1.3f;
        const float vlen = std::sqrt(vx * vx + vy * vy);
        const float max_speed = 1400.0f * scale_;
        if (vlen > max_speed) { vx *= max_speed / vlen; vy *= max_speed / vlen; }
        const float strength = std::clamp(vlen / (120.0f * scale_), 0.0f, 0.9f);

        const Color3 c = palette().cyclic(color_clock() * 0.08f) * (0.9f * dt * 60.0f / float(steps));
        for (int s = 1; s <= steps; ++s) {
            const float t = float(s) / float(steps);
            const float x = from.x + dx * t, y = from.y + dy * t;
            switch (tool) {
                case Tool::Wall: fluid_.paint_solid(x, y, brush, true); break;
                case Tool::Erase: fluid_.paint_solid(x, y, brush, false); break;
                case Tool::Paint: fluid_.splat(x, y, vx, vy, c.r, c.g, c.b, brush, strength); break;
                case Tool::Swirl:
                case Tool::SwirlReverse: {
                    const float speed = (tool == Tool::SwirlReverse ? -500.0f : 500.0f) * scale_;
                    fluid_.swirl(x, y, speed, brush * 1.6f);
                    const Color3 cs = c * 0.25f;
                    fluid_.splat(x, y, 0.0f, 0.0f, cs.r, cs.g, cs.b, brush, 0.0f);
                    break;
                }
            }
        }
    }

    float color_clock() const { return record_mode_ ? clock_ : float(GetTime()); }

    // ---- Input --------------------------------------------------------------
    void handle_keys() {
        if (IsKeyPressed(KEY_SPACE)) paused_ = !paused_;
        if (IsKeyPressed(KEY_N)) step_once_ = true;
        if (IsKeyPressed(KEY_R)) reset();
        if (IsKeyPressed(KEY_V)) view_ = View((int(view_) + 1) % int(View::Count));
        if (IsKeyPressed(KEY_C)) palette_ = (palette_ + 1) % int(palettes().size());
        if (IsKeyPressed(KEY_P)) set_particles(!show_particles_);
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
            Tool tool;
            if (ctrl) tool = left ? Tool::Wall : Tool::Erase;
            else if (left) tool = Tool::Paint;
            else tool = shift ? Tool::SwirlReverse : Tool::Swirl;
            apply_stroke(prev_, g, dt, tool, brush_);
        }
        prev_ = g;
    }

    void run_ambient(float dt) {
        // Three jets orbit the centre and aim (wobbling) at it, so their
        // streams collide and roll up into vortices.
        const float cx = float(W_) * 0.5f, cy = float(H_) * 0.5f;
        const float r = float(std::min(W_, H_)) * 0.36f;
        const float ax = W_ >= H_ ? 1.45f : 1.0f, ay = H_ > W_ ? 1.45f : 1.0f;
        for (int k = 0; k < 3; ++k) {
            const float a = sim_time_ * 0.3f + float(k) * 2.0944f;
            const float px = cx + r * std::cos(a) * ax;
            const float py = cy + r * std::sin(a) * ay;
            const float aim = std::atan2(cy - py, cx - px) + 0.7f * std::sin(sim_time_ * 0.8f + float(k) * 1.7f);
            const float speed = 260.0f * scale_;
            const Color3 c = palette().cyclic(sim_time_ * 0.05f + float(k) / 3.0f) * (0.55f * dt * 60.0f);
            fluid_.splat(px, py, std::cos(aim) * speed, std::sin(aim) * speed, c.r, c.g, c.b, 3.2f * scale_, 0.8f);
        }
    }

    void reset() {
        fluid_.clear();
        particles_.resize(particle_count_, fluid_);
        std::fill(part_px_.begin(), part_px_.end(), Rgba8{0, 0, 0, 255});
    }

    // ---- Director -----------------------------------------------------------
    Vector2 to_grid(Vector2 n) const {
        return {1.0f + n.x * float(W_ - 1), 1.0f + n.y * float(H_ - 1)};
    }

    void build_script() {
        record_mode_ = true;
        auto line = [](Vector2 a, Vector2 b) {
            return [a, b](float u) { return lerp2(a, b, smooth(u)); };
        };
        auto circle = [](Vector2 c, float r, float turns, float phase) {
            return [=](float u) {
                const float a = phase + kTau * turns * u;
                return Vector2{c.x + r * std::cos(a), c.y + r * std::sin(a) * 1.2f};
            };
        };
        const Vector2 mid{0.5f, 0.5f};

        segments_ = {
            // Act 1: hand-painted strokes through the jets' wake.
            {6.0f, 7.8f, Tool::Paint, 1.0f,
             [](float u) { return Vector2{0.08f + 0.84f * u, 0.5f + 0.22f * std::sin(kTau * u)}; }},
            {8.1f, 9.9f, Tool::Paint, 1.0f,
             [](float u) { return Vector2{0.92f - 0.84f * u, 0.5f - 0.22f * std::sin(kTau * u)}; }},
            {10.2f, 12.0f, Tool::Paint, 1.1f, circle(mid, 0.22f, 1.15f, 0.0f)},
            // Act 2: spin a big vortex.
            {12.3f, 15.8f, Tool::Swirl, 1.6f, circle(mid, 0.04f, 3.0f, 0.0f)},
            // Act 3: draw a wall, then throw fluid at it.
            {16.0f, 16.9f, Tool::Wall, 0.45f, line({0.66f, 0.28f}, {0.66f, 0.72f})},
            {17.2f, 18.4f, Tool::Paint, 1.0f, line({0.06f, 0.36f}, {0.55f, 0.48f})},
            {18.7f, 19.9f, Tool::Paint, 1.0f, line({0.06f, 0.66f}, {0.55f, 0.52f})},
            {20.2f, 23.4f, Tool::Paint, 0.9f,
             [](float u) { return Vector2{0.08f + 0.47f * u, 0.5f + 0.18f * std::sin(kTau * 2.0f * u)}; }},
            // Act 4: new palette, then particles off for the "ink" look.
            {24.2f, 26.3f, Tool::Paint, 1.1f,
             [](float u) {
                 return Vector2{0.5f + 0.34f * std::sin(kTau * u), 0.5f + 0.28f * std::sin(2.0f * kTau * u)};
             }},
            {26.6f, 28.4f, Tool::Paint, 1.2f, circle(mid, 0.25f, 0.9f, 1.0f)},
            {28.7f, 30.8f, Tool::Paint, 1.1f,
             [](float u) {
                 return Vector2{0.5f + 0.3f * std::sin(2.0f * kTau * u), 0.5f + 0.32f * std::cos(kTau * u)};
             }},
            // Act 5: show the physics fields.
            {31.0f, 33.8f, Tool::SwirlReverse, 1.5f, circle(mid, 0.12f, 1.5f, 0.5f)},
            {34.1f, 35.7f, Tool::Paint, 1.1f, line({0.1f, 0.2f}, {0.9f, 0.8f})},
            // Finale.
            {36.4f, 40.5f, Tool::Swirl, 1.8f, circle(mid, 0.18f, 1.6f, 0.0f)},
        };

        events_ = {
            {6.0f, [this] { ambient_ = false; }},
            {24.0f, [this] { fluid_.clear_solids(); palette_ = 1; }},
            {26.5f, [this] { set_particles(false); }},
            {28.6f, [this] { palette_ = 3; }},
            {31.0f, [this] { view_ = View::Curl; }},
            {34.0f, [this] { view_ = View::Velocity; }},
            {36.0f, [this] { view_ = View::Dye; palette_ = 0; set_particles(true); ambient_ = true; }},
        };

        captions_ = {
            {0.4f, 5.6f, "Everyone says AI can't write good C++."},
            {6.2f, 10.8f, "So I had one write a fluid simulator."},
            {11.2f, 15.8f, "Real Navier-Stokes physics. Real time. CPU only."},
            {16.2f, 23.6f, "Draw a wall - the fluid flows around it."},
            {24.3f, 30.8f, "Swap palettes. Drop the particles. Pure ink."},
            {31.2f, 35.8f, "Under the hood: vorticity & velocity fields"},
            {36.4f, 1e9f, "C++20 | 0 warnings | every core, every frame"},
        };
    }

    void direct(float t, float dt) {
        for (auto& e : events_)
            if (!e.done && t >= e.t) {
                e.fire();
                e.done = true;
            }

        cursor_active_ = false;
        for (std::size_t i = 0; i < segments_.size(); ++i) {
            const Segment& s = segments_[i];
            if (t < s.t0 || t > s.t1) continue;
            const float u = (t - s.t0) / (s.t1 - s.t0);
            const Vector2 g = to_grid(s.path(u));
            if (int(i) != active_segment_) {
                active_segment_ = int(i);
                dir_prev_ = to_grid(s.path(0.0f));
            }
            apply_stroke(dir_prev_, g, dt, s.tool, brush_ * s.brush);
            dir_prev_ = g;
            cursor_ = g;
            cursor_tool_ = s.tool;
            cursor_brush_ = brush_ * s.brush;
            cursor_active_ = true;
            break;
        }
        if (!cursor_active_) active_segment_ = -1;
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
        const float vel_scale = 1.0f / (90.0f * scale_);
        const Color3 warm{1.0f, 0.45f, 0.12f}, cool{0.12f, 0.5f, 1.0f};

        pool_.parallel_for(0, H_, [&](int y) {
            Rgba8* out = dye_px_.data() + std::size_t(y) * W_;
            for (int x = 0; x < W_; ++x) {
                const int k = fluid_.idx(x + 1, y + 1);
                if (solid[k]) {
                    out[x] = Rgba8{70, 78, 96, 255};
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
        pool_.parallel_for(0, out_h_, [&](int y) {
            Rgba8* row = part_px_.data() + std::size_t(y) * out_w_;
            for (int x = 0; x < out_w_; ++x) {
                row[x].r = std::uint8_t((row[x].r * fade) >> 8);
                row[x].g = std::uint8_t((row[x].g * fade) >> 8);
                row[x].b = std::uint8_t((row[x].b * fade) >> 8);
            }
        });
        particles_.draw(part_px_.data(), out_w_, out_h_, cell_px_, palette(), 0.55f);
    }

    // ---- Drawing ------------------------------------------------------------
    void draw_scene() {
        const float gw = float(W_) * cell_px_, gh = float(H_) * cell_px_;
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
        const int y0 = out_h_ - 74;
        DrawRectangle(12, y0, 760, 62, Color{0, 0, 0, 150});
        DrawText("LMB paint   RMB vortex (Shift: reverse)   Ctrl+LMB wall   Ctrl+RMB erase wall   Wheel brush size",
                 24, y0 + 10, 14, dim);
        DrawText("Space pause   N step   R reset   V view   C palette   P particles   B bloom   M advection", 24,
                 y0 + 28, 14, dim);
        DrawText("A ambient jets   [ ] vorticity   H hide help   F12 screenshot   Esc quit", 24, y0 + 46, 14, dim);
    }

    // ---- Record overlay -----------------------------------------------------
    void load_font() {
        const char* candidates[] = {"C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"};
        for (const char* path : candidates) {
            if (!FileExists(path)) continue;
            font_ = LoadFontEx(path, 112, nullptr, 0);
            if (font_.glyphCount > 0) {
                SetTextureFilter(font_.texture, TEXTURE_FILTER_BILINEAR);
                has_font_ = true;
                return;
            }
        }
    }

    Font font() const { return has_font_ ? font_ : GetFontDefault(); }

    void text_shadowed(const char* s, Vector2 pos, float size, Color col) const {
        const float o = std::max(2.0f, size * 0.05f);
        DrawTextEx(font(), s, {pos.x + o, pos.y + o}, size, 0.0f, Color{0, 0, 0, static_cast<unsigned char>(col.a * 0.7f)});
        DrawTextEx(font(), s, pos, size, 0.0f, col);
    }

    // Word-wraps `text` to max_w and draws it centred around y.
    void draw_caption(const std::string& text, float y, float size, float max_w, unsigned char alpha) const {
        std::vector<std::string> lines;
        std::string cur, word;
        auto flush_word = [&] {
            if (word.empty()) return;
            const std::string trial = cur.empty() ? word : cur + " " + word;
            if (!cur.empty() && MeasureTextEx(font(), trial.c_str(), size, 0.0f).x > max_w) {
                lines.push_back(cur);
                cur = word;
            } else {
                cur = trial;
            }
            word.clear();
        };
        for (char ch : text) {
            if (ch == ' ') flush_word();
            else word += ch;
        }
        flush_word();
        if (!cur.empty()) lines.push_back(cur);

        const float lh = size * 1.12f;
        float yy = y - lh * float(lines.size()) * 0.5f;
        for (const auto& l : lines) {
            const float w = MeasureTextEx(font(), l.c_str(), size, 0.0f).x;
            text_shadowed(l.c_str(), {(float(out_w_) - w) * 0.5f, yy}, size, Color{255, 255, 255, alpha});
            yy += lh;
        }
    }

    void draw_record_overlay() const {
        const bool vertical = out_h_ > out_w_;
        const float u = float(std::min(out_w_, out_h_));  // 1080 for both formats
        const float pad = u * 0.04f;

        // Brand + honest live stats (sim time is real CPU time per frame).
        text_shadowed("AURORA", {pad, pad}, u * 0.062f, Color{120, 255, 210, 255});
        const float small = u * 0.026f;
        text_shadowed(TextFormat("%.1f ms/frame  (%d fps capable)  |  %d threads  |  %dk particles", bench_ms_,
                                 int(1000.0 / std::max(bench_ms_, 0.1)), pool_.thread_count(),
                                 show_particles_ ? particles_.count() / 1000 : 0),
                      {pad, pad + u * 0.072f}, small, Color{215, 225, 240, 230});
        if (view_ != View::Dye)
            text_shadowed(TextFormat("view: %s field", view_name(view_)), {pad, pad + u * 0.072f + small * 1.3f},
                          small, Color{255, 200, 120, 240});

        // Virtual finger, so viewers see what is being done.
        if (cursor_active_) {
            const Vector2 p{(cursor_.x - 0.5f) * cell_px_, (cursor_.y - 0.5f) * cell_px_};
            const Color ring = cursor_tool_ == Tool::Wall ? Color{255, 210, 120, 200} : Color{255, 255, 255, 170};
            DrawCircleV(p, u * 0.012f, Color{255, 255, 255, 220});
            DrawRing(p, cursor_brush_ * cell_px_ * 1.1f, cursor_brush_ * cell_px_ * 1.1f + u * 0.004f, 0.0f, 360.0f,
                     48, ring);
        }

        // Captions with a short fade.
        for (const auto& c : captions_) {
            if (clock_ < c.t0 || clock_ > c.t1) continue;
            const float a = std::min({1.0f, (clock_ - c.t0) / 0.35f, (c.t1 - clock_) / 0.35f});
            const float size = u * (vertical ? 0.056f : 0.05f);
            const float y = float(out_h_) * (vertical ? 0.74f : 0.86f);
            draw_caption(c.text, y, size, float(out_w_) * 0.92f, static_cast<unsigned char>(255.0f * a));
            if (c.t1 > 1e8f) {
                const float a2 = std::clamp((clock_ - c.t0 - 1.0f) / 0.5f, 0.0f, 1.0f);
                draw_caption("aurora-fluid  -  cpp-aura-builds", y + size * (vertical ? 2.3f : 1.4f), size * 0.62f,
                             float(out_w_) * 0.86f, static_cast<unsigned char>(220.0f * a2));
            }
        }
    }

    // ---- State --------------------------------------------------------------
    ThreadPool pool_;  // first: everything else uses it
    Fluid fluid_;
    Particles particles_;

    int W_, H_, bw_, bh_;
    int out_w_, out_h_;
    float cell_px_;
    float scale_;  // 1.0 at the reference 400x225 grid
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

    // Record mode
    bool record_mode_ = false;
    float clock_ = 0.0f;
    double bench_ms_ = 0.0;  // median sim cost per frame, measured before recording
    std::vector<Segment> segments_;
    std::vector<Event> events_;
    std::vector<Caption> captions_;
    int active_segment_ = -1;
    Vector2 dir_prev_{0, 0}, cursor_{0, 0};
    Tool cursor_tool_ = Tool::Paint;
    float cursor_brush_ = 0.0f;
    bool cursor_active_ = false;
    Font font_{};
    bool has_font_ = false;
};

}  // namespace

int main(int argc, char** argv) {
    Options opt;
    int positional = 0;
    for (int a = 1; a < argc; ++a) {
        const std::string arg = argv[a];
        const bool has_val = a + 1 < argc;
        if (arg == "--shot" && has_val) opt.shot_after = float(std::atof(argv[++a]));
        else if (arg == "--record" && has_val) opt.record_path = argv[++a];
        else if (arg == "--seconds" && has_val) opt.seconds = std::clamp(float(std::atof(argv[++a])), 1.0f, 600.0f);
        else if (arg == "--ffmpeg" && has_val) opt.ffmpeg = argv[++a];
        else if (arg == "--vertical") opt.vertical = true;
        else if (positional == 0) { opt.grid_w = std::clamp(std::atoi(argv[a]), 64, 1280); ++positional; }
        else if (positional == 1) { opt.particles = std::clamp(std::atoi(argv[a]), 0, 2000000); ++positional; }
    }

    const bool recording = !opt.record_path.empty();
    int out_w = 1280, out_h = 720;
    int win_w = out_w, win_h = out_h;
    if (recording) {
        out_w = opt.vertical ? 1080 : 1920;
        out_h = opt.vertical ? 1920 : 1080;
        win_w = opt.vertical ? 405 : 960;
        win_h = opt.vertical ? 720 : 540;
        if (opt.grid_w < 0) opt.grid_w = opt.vertical ? 300 : 520;
        if (opt.particles < 0) opt.particles = 240000;
    } else {
        if (opt.grid_w < 0) opt.grid_w = 400;
        if (opt.particles < 0) opt.particles = 120000;
    }

    SetTraceLogLevel(LOG_WARNING);
    if (!recording) SetConfigFlags(FLAG_VSYNC_HINT);
    InitWindow(win_w, win_h, recording ? "Aurora - recording" : "Aurora - real-time fluid in C++20");
    int rc = 0;
    {
        App app(opt.grid_w, opt.particles, out_w, out_h);
        if (recording) {
            const bool ok = app.record(opt);
            if (!ok) {
                std::fprintf(stderr, "recording failed (is ffmpeg on PATH? use --ffmpeg <path>)\n");
                rc = 1;
            } else {
                std::printf("wrote %s\n", opt.record_path.c_str());
            }
        } else {
            app.run(opt.shot_after);
        }
    }
    CloseWindow();
    return rc;
}
