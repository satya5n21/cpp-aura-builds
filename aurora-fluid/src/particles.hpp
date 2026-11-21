#pragma once
// Massless tracer particles carried by the flow (RK2), stored as SoA.

#include <cstdint>
#include <vector>

#include "color.hpp"
#include "fluid.hpp"
#include "thread_pool.hpp"

namespace aurora {

class Particles {
public:
    void resize(int count, const Fluid& fluid);
    void update(const Fluid& fluid, float dt, ThreadPool& pool);

    // Additively plots each particle into an RGBA8 image of size w x h,
    // where one grid cell spans `cell_px` pixels.
    void draw(Rgba8* image, int w, int h, float cell_px, const Palette& pal, float intensity) const;

    [[nodiscard]] int count() const noexcept { return int(x_.size()); }

private:
    void respawn(int i, const Fluid& fluid, std::uint32_t& rng);

    std::vector<float> x_, y_, age_, life_, speed_;
    std::uint32_t frame_ = 0;
};

}  // namespace aurora
