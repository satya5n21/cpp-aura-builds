# Aurora — real-time fluid in C++20

Stir glowing smoke with your mouse. A full incompressible Navier–Stokes solver
runs **on the CPU, on every core**, at 60 FPS; the GPU only blits the result.

Measured on the dev machine: **118 FPS (vsync), 2.4 ms simulation per frame**
on a 400×225 grid with 120k particles, 12 threads.

## Build & run (Windows, WinLibs GCC)

```powershell
$env:PATH = "$env:LOCALAPPDATA\Microsoft\WinGet\Packages\BrechtSanders.WinLibs.POSIX.UCRT_Microsoft.Winget.Source_8wekyb3d8bbwe\mingw64\bin;$env:PATH"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
.\build\aurora.exe              # default 400x225 grid, 120k particles
.\build\aurora.exe 640 250000   # bigger grid, more particles
.\build\aurora.exe --shot 10    # save aurora_shot.png after 10 s and exit
```

raylib 5.5 comes from the official prebuilt package in
`third_party/raylib-5.5_win64_mingw-w64/`; if that folder is missing, CMake
builds raylib from source instead. The exe is statically linked, so it runs
without any DLLs.

## Controls

| Input | Action |
|---|---|
| Left drag | paint dye + push fluid |
| Right drag | spin a vortex (Shift = reverse) |
| Ctrl + Left / Right drag | draw / erase walls |
| Wheel | brush size |
| Space / N | pause / single step |
| V | view: dye, velocity, pressure, vorticity |
| C | color palette |
| P / B | particles / bloom |
| M | dye advection: MacCormack vs semi-Lagrangian |
| A | ambient jets (attract mode when idle) |
| [ / ] | vorticity confinement strength |
| R | reset · H help · F12 screenshot |

## What's inside

- `fluid.*` — Stable Fluids on a staggered **MAC grid** (velocities on cell
  faces → exact, checkerboard-free projection): vorticity confinement, RK2
  velocity advection, red-black SOR pressure solve (warm-started), MacCormack
  dye advection with a min/max limiter, user-drawn solid walls.
- `thread_pool.hpp` — fork-join pool with spin-then-`atomic::wait` workers,
  built for ~100 tiny parallel loops per frame.
- `particles.*` — SoA tracer particles advected with RK2, drawn with fading trails.
- `main.cpp` — input, tone mapping, CPU bloom (downsample + separable blur), HUD.
